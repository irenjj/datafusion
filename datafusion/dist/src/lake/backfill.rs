// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::path::Path as FsPath;
use std::sync::Arc;

use datafusion::arrow::array::{RecordBatchReader, UInt64Array};
use datafusion::arrow::compute::{concat_batches, take_record_batch};
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::catalog::TableProvider;
use datafusion::common::{
    DataFusionError, Result, exec_datafusion_err, exec_err, not_impl_err,
    plan_datafusion_err, plan_err,
};
use datafusion::datasource::physical_plan::FileScanConfigBuilder;
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::parquet::arrow::arrow_reader::{
    ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder,
};
use datafusion::physical_plan::{ExecutionPlan, stream::RecordBatchStreamAdapter};
use datafusion::prelude::SessionContext;
use datafusion_lake::backfill::{
    BackfillPlan, BackfillRuntime, BackfillTarget, bridge_backfill_stage,
    finalize_backfill, prepare_backfill, write_backfill_unit,
};
use datafusion_lake::dist::{LAKE_SCAN_PROTOCOL_NAME, LAKE_SCAN_PROTOCOL_VERSION};
use datafusion_lake::{
    LakeObjectStores, LakeSplitExt, LakeSplitPayload, LanceReadOnlyTable,
};
use datafusion_proto::protobuf::{
    PhysicalPlanNode, Schema as WireSchema, physical_expr_node::ExprType,
    physical_plan_node::PhysicalPlanType,
};
use futures::{TryStreamExt, stream};
use object_store::{ObjectStore, ObjectStoreExt, path::Path};
use prost::Message;
use sha2::{Digest, Sha256};
use url::Url;
use uuid::Uuid;

use super::{LakeScanPayload, lake_config};
use crate::StagePlan;
use crate::codec::VersionedExtensionNode;
use crate::fingerprint::split_fingerprint;
use crate::manifest_table::{PublishedStage, check_local_file, load_manifest};
use crate::plan::decode_lake_split;
use crate::sink::{BackfillOrder, SplitCheckpoint, stage_path};

pub(crate) fn backfill_order(
    stage: &StagePlan,
    row_key: Option<&str>,
) -> Option<BackfillOrder> {
    let plan = PhysicalPlanNode::decode(stage.plan_bytes.as_slice()).ok()?;
    let mut key = row_key.and_then(|name| {
        let mut fields = stage
            .output_schema
            .fields()
            .iter()
            .enumerate()
            .filter(|(_, field)| field.name() == name);
        let (index, _) = fields.next()?;
        fields.next().is_none().then_some(index)
    });
    let mut preserves_order = true;
    let mut node = &plan;
    loop {
        node = match node.physical_plan_type.as_ref()? {
            PhysicalPlanType::Projection(projection) => {
                key = key.and_then(|index| {
                    match projection.expr.get(index)?.expr_type.as_ref()? {
                        ExprType::Column(column) => Some(column.index as usize),
                        _ => None,
                    }
                });
                projection.input.as_deref()?
            }
            PhysicalPlanType::Filter(filter) => {
                if !filter.projection.is_empty() {
                    key = key.and_then(|index| {
                        filter.projection.get(index).map(|&i| i as usize)
                    });
                }
                filter.input.as_deref()?
            }
            PhysicalPlanType::CoalesceBatches(coalesce) => coalesce.input.as_deref()?,
            PhysicalPlanType::Extension(extension) if extension.plan_name.is_none() => {
                let named =
                    VersionedExtensionNode::decode(extension.node.as_slice()).ok()?;
                match (named.extension_name.as_str(), extension.inputs.as_slice()) {
                    (LAKE_SCAN_PROTOCOL_NAME, [])
                        if named.schema_version == LAKE_SCAN_PROTOCOL_VERSION =>
                    {
                        let payload =
                            LakeScanPayload::decode(named.payload.as_slice()).ok()?;
                        if let Some(output) = row_key {
                            let schema =
                                WireSchema::decode(payload.output_schema.as_deref()?)
                                    .ok()?;
                            return Some(
                                match key.and_then(|index| schema.columns.get(index)) {
                                    Some(field) => BackfillOrder::Key {
                                        source: field.name.clone(),
                                        output: output.into(),
                                    },
                                    None => BackfillOrder::RequiresKey,
                                },
                            );
                        }
                        return Some(
                            if preserves_order && unfiltered_lance(&payload.scan) {
                                BackfillOrder::Position
                            } else {
                                BackfillOrder::RequiresKey
                            },
                        );
                    }
                    ("df.llm.exec", [child]) if matches!(named.schema_version, 1 | 2) => {
                        preserves_order = false;
                        child
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
    }
}

fn unfiltered_lance(scan: &[u8]) -> bool {
    // The Lake v1 route exposes a scan payload, but no accessor for its pushed filter.
    let header = b"DFLKS1\0\x01\0\0\0";
    scan.strip_prefix(header)
        .and_then(|json| serde_json::from_slice::<serde_json::Value>(json).ok())
        .is_some_and(|scan| {
            scan["engine"] == "lance" && scan.get("filter").is_some_and(|f| f.is_null())
        })
}

/// Add the winning result columns of a complete Lance stage to its source dataset.
///
/// The source snapshot must still be current. Each fragment must supply every
/// visible row and the published stage must contain no DLQ rows. For plans
/// that may reorder rows, pass an unchanged, non-null unique source column
/// through the stage as its row key. The row key is consumed for alignment.
/// Deletion vectors retain their physical offsets in the new column files.
/// Returns the published Lance dataset version.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub async fn backfill_lance(
    ctx: &SessionContext,
    stage_store: ObjectStoreUrl,
    output_root: &Path,
    dataset: &str,
    stores: &LakeObjectStores,
) -> Result<u64> {
    let store = ctx.runtime_env().object_store(&stage_store)?;
    let stage = Arc::new(load_manifest(store.as_ref(), output_root).await?);
    let dataset = dataset_url(dataset)?;
    let (version, order, winners) = lance_winners(&stage, &dataset)?;
    let first = winners
        .values()
        .next()
        .expect("validated nonempty manifest")
        .checkpoint;
    let first_reader = winner_reader(store.as_ref(), &stage, first).await?;
    let input_schema = first_reader.schema();
    let mut first_reader = Some(first_reader);
    let key = match &order {
        BackfillOrder::Key { source, output } => {
            Some((source.as_str(), input_schema.index_of(output)?))
        }
        _ => None,
    };
    let columns: Vec<_> = (0..input_schema.fields().len())
        .filter(|&index| key.is_none_or(|(_, key_index)| index != key_index))
        .collect();
    let new_schema = Arc::new(input_schema.project(&columns)?);
    let runtime = BackfillRuntime::from(stores);
    let (plan, _) = prepare_backfill(
        BackfillTarget::Lance(dataset.as_str()),
        &new_schema,
        runtime,
    )
    .await
    .map_err(|error| storage_error(&dataset, "Prepare Lance backfill", error))?;
    if plan.dataset_version() != version {
        return plan_err!("Lance backfill source snapshot is stale");
    }
    let alignment = match key {
        Some((source, key_index)) => Some(Arc::new(
            KeyAlignment::open(ctx, &plan, stores, source, key_index).await?,
        )),
        None => None,
    };

    let columns = Arc::new(columns);
    let work = bridge_backfill_stage(
        &plan,
        winners
            .values()
            .map(|winner| (winner.checkpoint.split_id, winner.lake_file.as_slice())),
        winners.iter().map(|(&fragment, winner)| {
            (
                winner.checkpoint.split_id,
                (fragment, winner.checkpoint.clone()),
            )
        }),
        |(fragment, split)| {
            let cached = if split.split_id == first.split_id {
                first_reader.take()
            } else {
                None
            };
            let store = Arc::clone(&store);
            let stage = Arc::clone(&stage);
            let input_schema = Arc::clone(&input_schema);
            let new_schema = Arc::clone(&new_schema);
            let columns = Arc::clone(&columns);
            let alignment = alignment.clone();
            async move {
                let reader = match cached {
                    Some(reader) => reader,
                    None => winner_reader(store.as_ref(), &stage, &split).await?,
                };
                if reader.schema() != input_schema {
                    return exec_err!(
                        "Lance backfill winner schemas differ across splits"
                    );
                }
                if let Some(alignment) = alignment {
                    let rows = reader.collect::<std::result::Result<Vec<_>, _>>()?;
                    let rows = concat_batches(&input_schema, &rows)?;
                    let rows =
                        alignment.align(fragment, rows).await?.project(&columns)?;
                    Ok(batch_stream(new_schema, stream::iter([Ok(rows)])))
                } else {
                    let rows = reader.map(move |batch| Ok(batch?.project(&columns)?));
                    Ok(batch_stream(new_schema, stream::iter(rows)))
                }
            }
        },
    )?;
    let attempt = Uuid::new_v4().to_string();
    let mut receipts = Vec::with_capacity(work.len());
    for (unit, batches) in work {
        receipts.push(
            write_backfill_unit(&plan, &unit, &attempt, batches, runtime)
                .await
                .map_err(|error| {
                    storage_error(
                        &dataset,
                        &format!(
                            "Write Lance backfill fragment {} with copy-if-not-exists",
                            unit.fragment_id
                        ),
                        error,
                    )
                })?,
        );
    }
    finalize_backfill(&plan, &receipts, runtime)
        .await
        .map_err(|error| {
            storage_error(
                &dataset,
                "Publish Lance backfill manifest with atomic PutMode::Create",
                error,
            )
        })
}

fn batch_stream(
    schema: SchemaRef,
    batches: impl futures::Stream<Item = Result<RecordBatch>> + Send + 'static,
) -> SendableRecordBatchStream {
    Box::pin(RecordBatchStreamAdapter::new(schema, batches))
}

struct LanceWinner<'a> {
    checkpoint: &'a SplitCheckpoint,
    lake_file: Vec<u8>,
}

fn lance_winners<'a>(
    stage: &'a PublishedStage,
    target: &Url,
) -> Result<(u64, BackfillOrder, BTreeMap<u32, LanceWinner<'a>>)> {
    let mut baseline = None;
    let mut winners = BTreeMap::new();
    for split in &stage.manifest.splits {
        let source = split.lake_source.as_ref().ok_or_else(|| {
            plan_datafusion_err!(
                "Lance backfill requires Lake split provenance in the stage manifest"
            )
        })?;
        if split_fingerprint(&stage.manifest.plan_fingerprint, &source.file_proto)
            != split.split_fingerprint
        {
            return plan_err!(
                "Lake split provenance fingerprint differs from the winning checkpoint"
            );
        }
        let (lake, lake_file) = decode_lake_split(&source.file_proto)?;
        let LakeSplitPayload::Lance {
            dataset_uri,
            dataset_version,
            fragment_id,
            row_ranges,
            ..
        } = lake.payload
        else {
            return not_impl_err!(
                "Paimon backfill requires atomic schema-and-snapshot publication"
            );
        };
        if &dataset_url(&dataset_uri)? != target {
            return plan_err!(
                "Lance backfill target differs from the stage source dataset"
            );
        }
        if row_ranges.is_some() {
            return plan_err!(
                "Lance backfill requires complete fragments without row ranges"
            );
        }
        let identity = (dataset_version, &source.order);
        if *baseline.get_or_insert(identity) != identity {
            return plan_err!(
                "Lance backfill winners disagree about snapshot or row order"
            );
        }
        if winners
            .insert(
                fragment_id,
                LanceWinner {
                    checkpoint: split,
                    lake_file,
                },
            )
            .is_some()
        {
            return plan_err!("Duplicate winning split for Lance fragment {fragment_id}");
        }
    }
    if stage.manifest.dlq_rows != 0 {
        return plan_err!("Lance backfill requires a stage with zero DLQ rows");
    }
    let (version, order) = baseline.expect("validated nonempty manifest");
    if matches!(order, BackfillOrder::RequiresKey) {
        return plan_err!(
            "Lance backfill requires all visible rows and an unchanged source --row-key for this stage"
        );
    }
    Ok((version, order.clone(), winners))
}

fn dataset_url(uri: &str) -> Result<Url> {
    let parsed = if FsPath::new(uri).is_absolute() {
        Url::from_file_path(uri).ok()
    } else {
        Url::parse(uri).ok()
    };
    let mut url = parsed
        .ok_or_else(|| plan_datafusion_err!("Lance backfill requires a dataset URI"))?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return plan_err!("Lance backfill requires a credential-free dataset URI");
    }
    url.path_segments_mut()
        .map_err(|()| plan_datafusion_err!("Invalid Lance dataset URI"))?
        .pop_if_empty();
    Ok(url)
}

async fn winner_reader(
    store: &dyn ObjectStore,
    stage: &PublishedStage,
    split: &SplitCheckpoint,
) -> Result<ParquetRecordBatchReader> {
    let relative = &split.files.data_rel_path;
    if let Some(root) = &stage.local_root {
        check_local_file(&root.join(relative)).await?;
    }
    let path = stage_path(&stage.stage_root, relative);
    let bytes = store.get(&path).await?.bytes().await?;
    if bytes.len() as u64 != split.files.data_bytes
        || hex::encode(Sha256::digest(&bytes)) != split.files.data_sha256
    {
        return exec_err!("Lance backfill winner size or checksum differs at {path}");
    }
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
    if u64::try_from(reader.metadata().file_metadata().num_rows()).ok()
        != Some(split.files.output_rows)
    {
        return exec_err!("Lance backfill winner row count differs at {path}");
    }
    Ok(reader.build()?)
}

struct KeyAlignment {
    scan: Arc<dyn ExecutionPlan>,
    partitions: HashMap<u32, usize>,
    task_ctx: Arc<TaskContext>,
    key_index: usize,
}

impl KeyAlignment {
    async fn open(
        ctx: &SessionContext,
        plan: &BackfillPlan,
        stores: &LakeObjectStores,
        source: &str,
        key_index: usize,
    ) -> Result<Self> {
        let table = LanceReadOnlyTable::open_with_stores(
            plan.dataset_uri(),
            Some(plan.dataset_version()),
            &Default::default(),
            stores,
        )
        .await?;
        let index = table.schema().index_of(source)?;
        let scan = table.scan(&ctx.state(), Some(&[index]), &[], None).await?;
        let config = lake_config(scan.as_ref())
            .ok_or_else(|| plan_datafusion_err!("Missing Lance backfill source scan"))?;
        let mut partitions = HashMap::new();
        for (partition, group) in config.file_groups.iter().enumerate() {
            let [file] = group.files() else {
                return plan_err!(
                    "Lance backfill key scan requires one fragment per partition"
                );
            };
            let Some(LakeSplitExt {
                payload:
                    LakeSplitPayload::Lance {
                        fragment_id,
                        row_ranges: None,
                        ..
                    },
                ..
            }) = file.extension::<LakeSplitExt>()
            else {
                return plan_err!(
                    "Lance backfill key scan requires whole Lance fragments"
                );
            };
            if partitions.insert(*fragment_id, partition).is_some() {
                return plan_err!(
                    "Duplicate Lance backfill source fragment {fragment_id}"
                );
            }
        }
        // Keep each partition pinned to its fragment even when file streams can steal work.
        let scan = DataSourceExec::from_data_source(
            FileScanConfigBuilder::from(config.clone())
                .with_preserve_order(true)
                .build(),
        );
        Ok(Self {
            scan,
            partitions,
            task_ctx: ctx.task_ctx(),
            key_index,
        })
    }

    async fn align(&self, fragment: u32, rows: RecordBatch) -> Result<RecordBatch> {
        let partition = self.partitions.get(&fragment).ok_or_else(|| {
            plan_datafusion_err!("Missing Lance backfill source fragment {fragment}")
        })?;
        let winner_keys = rows.column(self.key_index);
        if winner_keys.logical_null_count() != 0 {
            return plan_err!("Lance backfill winner row keys must be non-null");
        }
        let encoder =
            RowConverter::new(vec![SortField::new(winner_keys.data_type().clone())])?;
        let mut source_keys = HashMap::new();
        let mut batches = self.scan.execute(*partition, Arc::clone(&self.task_ctx))?;
        while let Some(batch) = batches.try_next().await? {
            let keys = batch.column(0);
            if keys.logical_null_count() != 0 {
                return plan_err!("Lance backfill source row keys must be non-null");
            }
            for key in encoder.convert_columns(std::slice::from_ref(keys))?.iter() {
                let visible_offset = source_keys.len();
                if source_keys
                    .insert(key.data().to_vec(), visible_offset)
                    .is_some()
                {
                    return plan_err!(
                        "Lance backfill source row keys must be unique per fragment"
                    );
                }
            }
        }
        if source_keys.len() != rows.num_rows() {
            return plan_err!(
                "Lance backfill requires all visible rows of fragment {fragment}: expected {}, got {}",
                source_keys.len(),
                rows.num_rows()
            );
        }
        let mut indices = vec![0; rows.num_rows()];
        let encoded = encoder.convert_columns(std::slice::from_ref(winner_keys))?;
        for (row, key) in encoded.iter().enumerate() {
            let offset = source_keys.remove(key.data()).ok_or_else(|| {
                plan_datafusion_err!("Lance backfill winner row key is missing or repeated in fragment {fragment}")
            })?;
            indices[offset] = row as u64;
        }
        Ok(take_record_batch(&rows, &UInt64Array::from(indices))?)
    }
}

fn storage_error(uri: &Url, operation: &str, error: DataFusionError) -> DataFusionError {
    if uri.scheme() != "s3" {
        return error;
    }
    let store_error = std::iter::successors(error.source(), |&source| source.source())
        .find_map(|source| source.downcast_ref::<object_store::Error>());
    // Gateway responses may echo signed request details.
    let reason = match store_error {
        Some(
            object_store::Error::NotSupported { .. }
            | object_store::Error::NotImplemented { .. },
        ) => "operation unsupported by the configured store",
        Some(
            object_store::Error::AlreadyExists { .. }
            | object_store::Error::Precondition { .. },
        ) => "object store precondition failed",
        Some(object_store::Error::PermissionDenied { .. }) => "access denied",
        Some(object_store::Error::Unauthenticated { .. }) => "authentication failed",
        Some(object_store::Error::NotFound { .. }) => "object not found",
        Some(_) => "object store request failed",
        None if matches!(
            error.find_root(),
            DataFusionError::External(_) | DataFusionError::IoError(_)
        ) =>
        {
            "storage request failed"
        }
        None => return error,
    };
    exec_datafusion_err!("{operation} at {uri}: {reason}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s3_publication_failure_reports_operation_and_path_without_gateway_body() {
        let uri = Url::parse("s3://fixture/source%20data.lance").unwrap();
        let error =
            DataFusionError::External(Box::new(object_store::Error::PermissionDenied {
                path: "source data.lance/data/columns.lance".into(),
                source: "gateway echoed fixture-credential".into(),
            }))
            .context("CopyMode::Create failed");
        let error =
            storage_error(&uri, "Write fragment 3 with copy-if-not-exists", error);
        let message = error.to_string();
        assert!(
            message.contains("Write fragment 3 with copy-if-not-exists"),
            "{message}"
        );
        assert!(message.contains(uri.as_str()), "{message}");
        assert!(message.contains("access denied"), "{message}");
        assert!(!message.contains("fixture-credential"));
    }
}
