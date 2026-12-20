use std::collections::{HashMap, VecDeque};
use the_blockheads_tools_lib::game::{
    block::{Block, BlockBytes, BlockMut, NUM_BYTES_PER_BLOCK},
    coord::{BlockCoord, ChunkBlockCoord, ChunkCoord},
    db::{dynamic_world_v2::DynamicWorldV2, world_db::WorldDb, world_v2::WorldV2},
    dynamic_object::{AnyDynamicObject, DynamicObjectType, blockhead::Blockhead},
    dynamic_world::ChunkDynamicObjects,
};

use crate::app::ChunkCache;

// Keeps track of previous and maybe future states.
// The undo and redo are reversible operations, see `Diff` trait.
pub struct DiffStack<D> {
    undos: VecDeque<D>,
    redos: VecDeque<D>,

    // FIFO, discard oldest diffs once the `undos` size exceeds the value if it is `Some`
    max_undos: Option<usize>,
}

impl<D> DiffStack<D> {
    pub fn new(max_undos: Option<usize>) -> Self {
        Self {
            undos: VecDeque::new(),
            redos: VecDeque::new(),

            max_undos,
        }
    }
}

pub trait Diff<S> {
    // say user replaced block at 123, 45 from stone to dirt, undo is change that from dirt to stone
    // i.e. backwards
    // must be idempotent
    fn undo(&self, state: &mut S);

    // forwards
    // must be idempotent
    fn redo(&self, state: &mut S);
}

impl<D> DiffStack<D> {
    // ui needs to use this info to disable or enable the undo button
    pub fn can_undo(&self) -> bool {
        !self.undos.is_empty()
    }

    // same for redo
    pub fn can_redo(&self) -> bool {
        !self.redos.is_empty()
    }

    pub fn undo<S>(&mut self, state: &mut S)
    where
        D: Diff<S>,
    {
        if let Some(diff) = self.undos.pop_back() {
            diff.undo(state);
            self.redos.push_back(diff);
        }
    }

    pub fn redo<S>(&mut self, state: &mut S)
    where
        D: Diff<S>,
    {
        if let Some(diff) = self.redos.pop_back() {
            diff.redo(state);
            self.undos.push_back(diff);
        }
    }

    // `diff` must describe changes that have already been applied to `state`;
    // it is only stored, not re-applied.
    pub fn push(&mut self, diff: D) {
        self.redos.clear();
        self.undos.push_back(diff);
        if let Some(max_undos) = self.max_undos
            && self.undos.len() > max_undos
        {
            self.undos.pop_front();
        }
    }
}

// The world state a `Diff` operates on: the decompressed chunk cache plus the
// world db backing it (mutable so dynamic objects can be added/removed).
pub struct BlockEditState<'a> {
    pub chunk_cache: &'a mut ChunkCache,
    pub world_db: &'a mut WorldDb,
}

struct BlockDiff {
    pos: BlockCoord,
    prev: BlockBytes,
    next: BlockBytes,
}

// stores all diffs in a single draw, i.e. from mouse button down, to mouse botton up
#[derive(Default)]
pub struct DrawBlocksDiff {
    diffs: Vec<BlockDiff>,
    // pos -> index into `diffs`, so repeated writes to the same block within one
    // stroke only keep the first `prev` and the latest `next`
    index: HashMap<BlockCoord, usize>,
}

impl DrawBlocksDiff {
    pub fn is_empty(&self) -> bool {
        self.diffs.is_empty()
    }

    // Records one block write. `prev` must be the block bytes from before this
    // stroke first touched `pos`; `next` is what the block is being set to.
    pub fn record(&mut self, pos: BlockCoord, prev: BlockBytes, next: [u8; NUM_BYTES_PER_BLOCK]) {
        if let Some(&i) = self.index.get(&pos) {
            self.diffs[i].next = BlockBytes::new(next);
        } else {
            self.index.insert(pos, self.diffs.len());
            self.diffs.push(BlockDiff {
                pos,
                prev,
                next: BlockBytes::new(next),
            });
        }
    }

    fn apply(&self, state: &mut BlockEditState<'_>, redo: bool) {
        for diff in &self.diffs {
            let bytes = if redo {
                diff.next.as_bytes()
            } else {
                diff.prev.as_bytes()
            };
            let bytes = *bytes;
            if let Some(chunk) = state
                .chunk_cache
                .get_chunk_mut(diff.pos.into(), state.world_db)
            {
                let chunk_block_coord: ChunkBlockCoord = diff.pos.into();
                {
                    let mut chunk_view_mut = chunk.view_mut();
                    *chunk_view_mut
                        .block_at_mut(chunk_block_coord)
                        .as_mut_bytes() = bytes;
                }
                state.chunk_cache.mark_voxel_outdated(diff.pos);
            }
        }
    }
}

fn dw_snapshot(
    state: &BlockEditState<'_>,
    chunk: ChunkCoord,
    ty: DynamicObjectType,
    index: usize,
) -> Option<AnyDynamicObject> {
    state
        .world_db
        .dw
        .chunk_at(chunk)
        .and_then(|c| c.get(ty, index))
        .map(|r| r.to_owned())
}

fn dw_entry<'a>(
    state: &'a mut BlockEditState<'_>,
    chunk: ChunkCoord,
) -> &'a mut ChunkDynamicObjects {
    state
        .world_db
        .dw
        .entry(chunk)
        .or_insert_with(Default::default)
}

// A single dynamic-object mutation inside a chunk.
pub enum DwOp {
    // `obj` was inserted at `index`; undo removes it, redo inserts it back.
    Insert {
        chunk: ChunkCoord,
        index: usize,
        obj: AnyDynamicObject,
    },
    // `obj` was removed from `index`; undo inserts it back, redo removes it.
    Remove {
        chunk: ChunkCoord,
        index: usize,
        obj: AnyDynamicObject,
    },
    // The object at `index` changed from `prev` to `next`.
    Set {
        chunk: ChunkCoord,
        index: usize,
        prev: AnyDynamicObject,
        next: AnyDynamicObject,
    },
}

impl DwOp {
    fn apply(&self, state: &mut BlockEditState<'_>, redo: bool) {
        let chunk = match self {
            DwOp::Insert { chunk, .. } | DwOp::Remove { chunk, .. } | DwOp::Set { chunk, .. } => {
                *chunk
            }
        };
        match self {
            DwOp::Insert { chunk, index, obj } => {
                let ty = obj.obj_type();
                let at = dw_snapshot(state, *chunk, ty, *index);
                if redo {
                    if at.as_ref() != Some(obj) {
                        dw_entry(state, *chunk).insert_at(*index, obj.clone());
                    }
                } else if at.as_ref() == Some(obj) {
                    dw_entry(state, *chunk).remove_obj(obj, *index);
                }
            }
            DwOp::Remove { chunk, index, obj } => {
                let ty = obj.obj_type();
                let at = dw_snapshot(state, *chunk, ty, *index);
                if redo {
                    if at.as_ref() == Some(obj) {
                        dw_entry(state, *chunk).remove_obj(obj, *index);
                    }
                } else if at.as_ref() != Some(obj) {
                    dw_entry(state, *chunk).insert_at(*index, obj.clone());
                }
            }
            DwOp::Set {
                chunk,
                index,
                prev,
                next,
            } => {
                let ty = next.obj_type();
                let at = dw_snapshot(state, *chunk, ty, *index);
                let (from, to) = if redo { (prev, next) } else { (next, prev) };
                if at.as_ref() == Some(from) || at.as_ref() == Some(to) {
                    dw_entry(state, *chunk).set_obj(*index, to.clone());
                }
            }
        }
        state.chunk_cache.mark_mesh_outdated(chunk);
    }
}

// A blockhead value change; blockheads live in `world_db.main.blockheads`.
pub struct BlockheadOp {
    pub index: usize,
    pub prev: Blockhead,
    pub next: Blockhead,
}

impl BlockheadOp {
    fn apply(&self, state: &mut BlockEditState<'_>, redo: bool) {
        if let Some(blockhead) = state.world_db.main.blockheads.get_mut(self.index) {
            *blockhead = if redo {
                self.next.clone()
            } else {
                self.prev.clone()
            };
        }
    }
}

// A whole-struct value change for the world metadata windows.
pub enum WorldOp {
    WorldV2 {
        prev: Box<WorldV2>,
        next: Box<WorldV2>,
    },
    DynamicWorldV2 {
        prev: Box<DynamicWorldV2>,
        next: Box<DynamicWorldV2>,
    },
}

impl WorldOp {
    fn apply(&self, state: &mut BlockEditState<'_>, redo: bool) {
        match self {
            WorldOp::WorldV2 { prev, next } => {
                state.world_db.main.world_v2 = if redo {
                    (**next).clone()
                } else {
                    (**prev).clone()
                };
            }
            WorldOp::DynamicWorldV2 { prev, next } => {
                state.world_db.main.dynamic_world_v2 = if redo {
                    (**next).clone()
                } else {
                    (**prev).clone()
                };
            }
        }
    }
}

// One undoable unit: everything recorded between two commit points. The
// different op kinds touch disjoint parts of the world, so their relative
// order does not matter; `dw_ops` are applied in order on redo and reversed
// on undo since they can share chunks and indices.
#[derive(Default)]
pub struct EditDiff {
    blocks: DrawBlocksDiff,
    dw_ops: Vec<DwOp>,
    blockheads: Vec<BlockheadOp>,
    worlds: Vec<WorldOp>,
}

impl EditDiff {
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
            && self.dw_ops.is_empty()
            && self.blockheads.is_empty()
            && self.worlds.is_empty()
    }

    pub fn record_block(
        &mut self,
        pos: BlockCoord,
        prev: BlockBytes,
        next: [u8; NUM_BYTES_PER_BLOCK],
    ) {
        self.blocks.record(pos, prev, next);
    }

    pub fn record_dw_op(&mut self, op: DwOp) {
        self.dw_ops.push(op);
    }

    // Value edits trickle in over many frames; merge consecutive `Set` ops on
    // the same object so undo restores the value from before the edit session.
    pub fn record_dw_set(
        &mut self,
        chunk: ChunkCoord,
        index: usize,
        prev: AnyDynamicObject,
        next: AnyDynamicObject,
    ) {
        if let Some(DwOp::Set {
            chunk: c,
            index: i,
            prev: p,
            next: n,
        }) = self.dw_ops.last_mut()
            && *c == chunk
            && *i == index
            && p.obj_type() == next.obj_type()
        {
            *n = next;
            return;
        }
        self.dw_ops.push(DwOp::Set {
            chunk,
            index,
            prev,
            next,
        });
    }

    pub fn record_blockhead(&mut self, index: usize, prev: Blockhead, next: Blockhead) {
        if let Some(op) = self.blockheads.last_mut()
            && op.index == index
        {
            op.next = next;
            return;
        }
        self.blockheads.push(BlockheadOp { index, prev, next });
    }

    pub fn record_world_v2(&mut self, prev: WorldV2, next: WorldV2) {
        if let Some(WorldOp::WorldV2 { next: n, .. }) = self.worlds.last_mut() {
            **n = next;
        } else {
            self.worlds.push(WorldOp::WorldV2 {
                prev: Box::new(prev),
                next: Box::new(next),
            });
        }
    }

    pub fn record_dynamic_world_v2(&mut self, prev: DynamicWorldV2, next: DynamicWorldV2) {
        if let Some(WorldOp::DynamicWorldV2 { next: n, .. }) = self.worlds.last_mut() {
            **n = next;
        } else {
            self.worlds.push(WorldOp::DynamicWorldV2 {
                prev: Box::new(prev),
                next: Box::new(next),
            });
        }
    }

    fn apply(&self, state: &mut BlockEditState<'_>, redo: bool) {
        self.blocks.apply(state, redo);
        let n = self.dw_ops.len();
        for i in 0..n {
            let op = &self.dw_ops[if redo { i } else { n - 1 - i }];
            op.apply(state, redo);
        }
        for op in &self.blockheads {
            op.apply(state, redo);
        }
        for op in &self.worlds {
            op.apply(state, redo);
        }
    }
}

impl<'a> Diff<BlockEditState<'a>> for EditDiff {
    fn undo(&self, state: &mut BlockEditState<'a>) {
        self.apply(state, false);
    }

    fn redo(&self, state: &mut BlockEditState<'a>) {
        self.apply(state, true);
    }
}
