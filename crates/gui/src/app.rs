use super::{
    diff::{BlockEditState, DiffStack, DwOp, EditDiff},
    dw_impl::{DwUiContext, InfoUi, ObjFlags, block_content_type_drop_menu, block_type_drop_menu},
    fps_counter::FpsCounter,
    gpu::{
        Camera, GpuCoord, RenderSettings, Texture,
        dw::{DwBuf, DwChunkObjId, DwChunkObjIdUniform, ObjectType},
        voxel_util,
    },
    render::{GeometryBuffer, Render3dCallback, RenderResources},
    util::{FastRem, Pow2},
};
use eframe::{egui, egui_wgpu, emath::Rect, wgpu};
use glam::Vec3Swizzles;
use snafu::prelude::*;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(target_arch = "wasm32")]
use std::sync::mpsc::{Receiver, Sender, channel};
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
};
use the_blockheads_tools_lib::{
    DynArch,
    game::{
        block::{
            Block, BlockBytes, BlockContentType, BlockMut, BlockType, BlockViewMut,
            NUM_BYTES_PER_BLOCK,
        },
        chunk::{Chunk, Chunks},
        coord::{BlockCoord, ChunkBlockCoord, ChunkCoord},
        db::world_db::{WorldDb, WorldDbError},
        dynamic_object::{AnyDynamicObject, DynamicObjectType},
        dynamic_world::{ChunkDynamicObjects, DynamicWorld},
    },
};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
unsafe extern "C" {
    #[wasm_bindgen(js_namespace = window, js_name = worldEditorServerStatus)]
    fn world_editor_server_status() -> String;

    #[wasm_bindgen(js_namespace = window, js_name = worldEditorSave)]
    fn world_editor_save(data: &[u8]) -> js_sys::Promise;

    #[wasm_bindgen(js_namespace = window, js_name = worldEditorLoadError)]
    fn world_editor_load_error(error_message: &str);
}

enum ReaderState {
    #[cfg(not(target_arch = "wasm32"))]
    Native { open_path: Option<PathBuf> },

    #[cfg(target_arch = "wasm32")]
    Wasm {
        sender: Sender<Vec<u8>>,
        receiver: Receiver<Vec<u8>>,
    },
}

// Helper function to unify sync and async file reading on native & wasm
struct FileReader {
    state: ReaderState,
}

impl FileReader {
    fn new() -> Self {
        #[cfg(target_arch = "wasm32")]
        let (tx, rx) = channel();

        Self {
            #[cfg(not(target_arch = "wasm32"))]
            state: ReaderState::Native { open_path: None },
            #[cfg(target_arch = "wasm32")]
            state: ReaderState::Wasm {
                sender: tx,
                receiver: rx,
            },
        }
    }

    // Platform-specific helpers
    #[cfg(target_arch = "wasm32")]
    fn get_sender(&self) -> Sender<Vec<u8>> {
        match &self.state {
            ReaderState::Wasm { sender, .. } => sender.clone(),
        }
    }

    fn read_file(&mut self) -> Option<std::io::Result<Vec<u8>>> {
        match &mut self.state {
            #[cfg(not(target_arch = "wasm32"))]
            ReaderState::Native { open_path } => open_path.take().map(std::fs::read),
            #[cfg(target_arch = "wasm32")]
            ReaderState::Wasm { receiver, .. } => receiver.try_recv().ok().map(Ok),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InteractionTarget {
    Block(BlockCoord),
    DynamicObject {
        chunk_coord: ChunkCoord,
        id: DwChunkObjId,
    },
}

struct InteractionState {
    hover: Option<InteractionTarget>,
    select: Option<InteractionTarget>,

    hover_on_dyn_obj_id: Arc<Mutex<Option<(DwChunkObjId, ChunkCoord)>>>,

    selected_block_gpu: GpuCoord<BlockCoord>,
    hover_on_block_gpu: GpuCoord<BlockCoord>,
}

impl Default for InteractionState {
    fn default() -> Self {
        Self {
            hover: None,
            select: None,
            hover_on_dyn_obj_id: Arc::new(Mutex::new(None)),
            selected_block_gpu: GpuCoord::default(),
            hover_on_block_gpu: GpuCoord::default(),
        }
    }
}

impl InteractionState {
    fn set_hover_on_obj(&mut self, chunk_coord: ChunkCoord, id: DwChunkObjId) {
        self.hover = Some(InteractionTarget::DynamicObject { chunk_coord, id });
        self.hover_on_block_gpu.update(None);
    }

    fn set_hover_on_block(&mut self, block_coord: BlockCoord) {
        self.hover = Some(InteractionTarget::Block(block_coord));
        self.hover_on_block_gpu.update(Some(block_coord));
    }

    fn clear_hover(&mut self) {
        self.hover = None;
        self.hover_on_block_gpu.update(None);
    }

    fn set_select(&mut self, select: Option<InteractionTarget>) {
        self.select = select;
        if let Some(InteractionTarget::Block(block_coord)) = self.select {
            self.selected_block_gpu.update(Some(block_coord));
        } else {
            self.selected_block_gpu.update(None);
        }
    }

    fn clear(&mut self) {
        self.clear_hover();
        self.set_select(None);
    }

    fn copy_hover_to_select(&mut self) {
        self.set_select(match self.select == self.hover {
            true => None,
            false => self.hover,
        });
    }

    fn hover_on_id_uniform(&self) -> DwChunkObjIdUniform {
        match self.hover {
            Some(InteractionTarget::DynamicObject { id, chunk_coord }) => {
                Some((id, chunk_coord)).into()
            }
            _ => None.into(),
        }
    }

    fn selected_id_uniform(&self) -> DwChunkObjIdUniform {
        match self.select {
            Some(InteractionTarget::DynamicObject { id, chunk_coord }) => {
                Some((id, chunk_coord)).into()
            }
            _ => None.into(),
        }
    }
}

#[derive(Default)]
pub(crate) struct ChunkCache {
    // We can easily add eviction support here if memory usage becomes a concern.
    decompressed_chunks: HashMap<ChunkCoord, Chunk>,
    voxel_outdated: HashSet<ChunkCoord>,
    mesh_outdated: HashSet<ChunkCoord>,
}

impl ChunkCache {
    fn new() -> Self {
        Self::default()
    }

    fn clear(&mut self) {
        self.decompressed_chunks.clear();
        self.voxel_outdated.clear();
        self.mesh_outdated.clear();
    }

    pub(crate) fn mark_voxel_outdated<I: Into<ChunkCoord>>(&mut self, chunk_coord: I) {
        self.voxel_outdated.insert(chunk_coord.into());
    }

    pub(crate) fn mark_mesh_outdated<I: Into<ChunkCoord>>(&mut self, chunk_coord: I) {
        self.mesh_outdated.insert(chunk_coord.into());
    }

    pub(crate) fn get_chunk_mut<'a>(
        &'a mut self,
        chunk_coord: ChunkCoord,
        world_db: &WorldDb,
    ) -> Option<&'a mut Chunk> {
        if let std::collections::hash_map::Entry::Vacant(e) =
            self.decompressed_chunks.entry(chunk_coord)
        {
            let compressed_chunk = world_db.chunks.chunk_at(chunk_coord)?;
            let chunk = compressed_chunk.decompress().ok()?;
            e.insert(chunk);
        }
        self.decompressed_chunks.get_mut(&chunk_coord)
    }

    fn flush(&mut self, world_db: &mut WorldDb) {
        for (coord, chunk) in self.decompressed_chunks.drain() {
            if let Ok(compressed) = chunk.compress() {
                world_db.chunks.set_chunk_at(coord, compressed);
            }
        }
    }

    fn update_voxels(&mut self, queue: &wgpu::Queue, voxel_tex: &Texture) {
        for coord in self.voxel_outdated.drain() {
            if let Some(chunk) = self.decompressed_chunks.get(&coord) {
                voxel_util::set_chunk(queue, voxel_tex, coord, chunk);
            }
        }
    }

    fn update_meshes(&mut self, device: &wgpu::Device, dw: &mut DynamicWorld, dw_buf: &mut DwBuf) {
        for coord in self.mesh_outdated.drain() {
            if let Some(dw_chunk) = dw.chunk_at(coord) {
                dw_buf.set_chunk(device, coord, dw_chunk);
            }
        }
    }
}

#[derive(Debug, Snafu)]
pub enum EditorAppError {
    #[snafu(display("Failed to open world_db"))]
    OpenWorldDb { source: WorldDbError },
    #[snafu(display("Failed to save world_db"))]
    SaveWorldDb { source: WorldDbError },
    #[snafu(display("Failed to read world_db bytes"))]
    ReadWorldDbBytes { source: std::io::Error },
}

type Result<T> = std::result::Result<T, EditorAppError>;

// Different mode has different interaction logic
#[derive(Debug, Default, Clone, Copy, PartialEq)]
enum Mode {
    // drag: move around
    // hover: hover on block / dw object
    // left click: select block / dw object
    // scroll: zoom in / out
    #[default]
    View,

    // drag: draw blocks
    // hover: hover on block / dw object
    // left click: select block / dw object, if none then edit block / add dw object
    // middle click: sample block / dw object as reference
    // right click: apply the opposite edit action / delete dw_object
    // scroll: zoom in / out
    Edit,
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
enum EditDrawTarget {
    #[default]
    Block,
    DwObj,
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
enum EditDrawShape {
    #[default]
    Pen,
    Rect,
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
enum EditAction {
    #[default]
    Draw,
    Erase,
}

#[derive(Debug, Clone)]
struct BlockData([u8; NUM_BYTES_PER_BLOCK]);

impl BlockData {
    fn view_mut(&mut self) -> BlockViewMut<'_> {
        BlockViewMut::new(&mut self.0)
    }

    fn new(fg: BlockType, bg: BlockType, content: BlockContentType) -> Self {
        let mut data = Self([0; NUM_BYTES_PER_BLOCK]);
        let mut view_mut = data.view_mut();
        view_mut.set_fg(fg);
        view_mut.set_bg(bg);
        view_mut.set_content(content);
        data
    }

    fn from_bytes(bytes: [u8; NUM_BYTES_PER_BLOCK]) -> Self {
        Self(bytes)
    }

    fn as_bytes(&self) -> &[u8; NUM_BYTES_PER_BLOCK] {
        &self.0
    }
}

#[derive(Debug, Clone)]
struct EditModeSettings {
    block: BlockData,
    erase_block: BlockData,
    dyn_obj: AnyDynamicObject,
    dyn_obj_snap: bool,
    target: EditDrawTarget,
    shape: EditDrawShape,
    action: EditAction,
}

impl Default for EditModeSettings {
    fn default() -> Self {
        Self {
            block: BlockData::new(BlockType::Dirt, BlockType::Dirt, BlockContentType::Nothing),
            erase_block: BlockData::new(BlockType::Air, BlockType::Air, BlockContentType::Nothing),
            dyn_obj: AnyDynamicObject::default(),
            dyn_obj_snap: true,
            target: EditDrawTarget::default(),
            shape: EditDrawShape::default(),
            action: EditAction::default(),
        }
    }
}

pub struct EditorApp {
    world_db: Option<WorldDb>,
    chunk_cache: ChunkCache,
    dw_buf: DwBuf,
    camera: Camera,

    show_settings: bool,
    show_world_info: bool,
    fps_counter: FpsCounter,
    mode: Mode,
    edit_mode_settings: EditModeSettings,
    edit_rect_drag_primary: Option<BlockCoord>,
    edit_rect_drag_secondary: Option<BlockCoord>,
    edit_diff_stack: DiffStack<EditDiff>,
    edit_pending: EditDiff,
    edit_pending_last_change: f64,
    blockheads_gpu_dirty: bool,

    interaction_state: InteractionState,

    file_reader: FileReader,
    load_err: Option<EditorAppError>,
    save_err: Option<EditorAppError>,
    #[cfg(target_arch = "wasm32")]
    save_status: Arc<Mutex<Option<String>>>,

    world_viewport_rect: Rect,
    mouse_pos: Option<(f32, f32)>,
    render_settings: RenderSettings,
    hd_textures_changed: bool,
    notice: Option<(String, f64)>,
    is_mobile: bool,
}

impl EditorApp {
    pub fn new(cc: &eframe::CreationContext) -> Self {
        Self::new_internal(cc)
    }

    #[cfg(target_arch = "wasm32")]
    pub fn with_initial_data(cc: &eframe::CreationContext, data: Vec<u8>) -> Self {
        let app = Self::new_internal(cc);
        app.file_reader.get_sender().send(data).ok();
        app
    }

    fn new_internal(cc: &eframe::CreationContext) -> Self {
        let state = cc
            .wgpu_render_state
            .as_ref()
            .expect("CreationContext should have RenderState");
        let device = &state.device;

        let camera = Camera::default();
        let interaction_state = InteractionState::default();
        let render_settings = RenderSettings::default();
        let render_resources = RenderResources::new(
            state,
            camera.create_buffer(device),
            interaction_state
                .selected_block_gpu
                .uniform()
                .create_buffer(device),
            interaction_state
                .hover_on_block_gpu
                .uniform()
                .create_buffer(device),
            interaction_state.hover_on_dyn_obj_id.clone(),
            render_settings.hd_textures,
        );

        state
            .renderer
            .write()
            .callback_resources
            .insert(render_resources);

        Self {
            world_db: None,
            chunk_cache: ChunkCache::new(),
            dw_buf: DwBuf::new(),
            camera,

            show_settings: false,
            show_world_info: false,
            fps_counter: FpsCounter::new(2.0),
            mode: Mode::default(),
            edit_mode_settings: EditModeSettings::default(),
            edit_rect_drag_primary: None,
            edit_rect_drag_secondary: None,
            edit_diff_stack: DiffStack::new(Some(100)),
            edit_pending: EditDiff::default(),
            edit_pending_last_change: 0.0,
            blockheads_gpu_dirty: false,

            interaction_state,

            file_reader: FileReader::new(),
            load_err: None,
            save_err: None,
            #[cfg(target_arch = "wasm32")]
            save_status: Arc::new(Mutex::new(None)),

            world_viewport_rect: Rect::from_x_y_ranges(
                0.0..=GeometryBuffer::DEFAULT_WIDTH as f32,
                0.0..=GeometryBuffer::DEFAULT_HEIGHT as f32,
            ),
            mouse_pos: None,
            render_settings: RenderSettings::default(),
            hd_textures_changed: false,
            notice: None,
            is_mobile: false,
        }
    }

    fn open_world_db(
        &mut self,
        data: Vec<u8>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        render_resources: &mut RenderResources,
    ) -> Result<()> {
        let mut world_db = WorldDb::from_bytes(&data).context(OpenWorldDbSnafu)?;
        let spawn_x = world_db.main.world_v2.start_portal_pos_x;
        let spawn_y = world_db.main.world_v2.start_portal_pos_y - 1;

        let new_world_width_macro = world_db.main.world_v2.world_width_macro;
        let world_dim_x = new_world_width_macro * Chunk::NUM_BLOCK_PER_ROW as u32;
        let world_block_width = world_dim_x as f32;

        // By default we look at start portal, wrapped into [0, world_width)
        let wrapped_spawn_x = (spawn_x as f32).rem_euclid(world_block_width);
        *self.camera.world_offset_mut() = glam::Vec3::new(wrapped_spawn_x, spawn_y as f32, 20.0);

        // Only allocate a new voxel buffer when the new world is wider than the current one.
        // Reusing the existing (larger) buffer avoids a VRAM allocation on every world load.
        let old_world_width_macro = self
            .world_db
            .as_ref()
            .map(|db| db.main.world_v2.world_width_macro)
            .unwrap_or(0);
        if new_world_width_macro != old_world_width_macro {
            render_resources.replace_voxel_tex(
                device,
                queue,
                voxel_util::create_texture(device, queue, new_world_width_macro as usize),
                world_dim_x,
            );
        }
        voxel_util::set_chunks(
            queue,
            render_resources.voxel_tex(),
            &mut world_db.chunks,
            new_world_width_macro as usize,
        );

        self.dw_buf.clear();
        for chunk_y in 0..Chunks::NUM_CHUNK_PER_COL {
            for chunk_x in 0..world_db.main.world_v2.world_width_macro {
                let chunk_coord = ChunkCoord::new(chunk_x, chunk_y as u8).unwrap();
                if !self.dw_buf.has_chunk(chunk_coord)
                    && let Some(chunk) = world_db.dw.chunk_at(chunk_coord)
                {
                    self.dw_buf.set_chunk(device, chunk_coord, chunk);
                }
            }
        }
        self.dw_buf
            .set_blockheads(device, &world_db.main.blockheads);

        self.world_db = Some(world_db);
        self.interaction_state.clear();
        self.chunk_cache.clear();
        self.edit_pending = EditDiff::default();
        self.edit_diff_stack = DiffStack::new(Some(100));

        Ok(())
    }

    fn render_menu_bar(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if self.is_mobile {
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    self.render_save_button(ui);
                    self.render_undo_redo_buttons(ui);
                    ui.separator();
                    self.render_mode_toggle(ui);
                    ui.separator();
                    ui.menu_button("More", |ui| {
                        self.render_grid_toggle(ui);
                        self.render_settings_toggle(ui);
                        self.render_world_info_toggle(ui);
                        ui.separator();
                        self.render_reset_camera_button(ui);
                        ui.separator();
                        self.render_camera_drag_values(ui);
                    });
                });
                // Status text is too long for the button row on mobile;
                // give it its own wrapping row underneath.
                #[cfg(target_arch = "wasm32")]
                ui.horizontal_wrapped(|ui| {
                    self.render_save_status(ui);
                });
            });
        } else {
            ui.horizontal(|ui| {
                self.render_save_button(ui);
                self.render_save_status(ui);
                self.render_undo_redo_buttons(ui);
                self.render_reset_camera_button(ui);
                ui.separator();
                self.render_grid_toggle(ui);
                self.render_settings_toggle(ui);
                self.render_world_info_toggle(ui);
                ui.separator();
                self.render_mode_toggle(ui);
                ui.separator();
                self.render_camera_drag_values(ui);
            });
        }

        if let Some(state) = frame.wgpu_render_state()
            && let Some(read_result) = self.file_reader.read_file()
            && let Err(e) = read_result
                .context(ReadWorldDbBytesSnafu)
                .and_then(|bytes| {
                    let mut write_renderer = state.renderer.write();
                    let r = write_renderer
                        .callback_resources
                        .get_mut::<RenderResources>()
                        .expect("should have render resources");
                    self.open_world_db(bytes, &state.device, &state.queue, r)
                })
        {
            let error_message = e.to_string();
            self.load_err = Some(e);
            #[cfg(target_arch = "wasm32")]
            world_editor_load_error(&error_message);
            #[cfg(not(target_arch = "wasm32"))]
            let _ = error_message;
        }
    }

    fn render_save_button(&mut self, ui: &mut egui::Ui) {
        if ui.button("Save").clicked()
            && let Some(world_db) = self.world_db.as_mut()
        {
            self.chunk_cache.flush(world_db);
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(save_path) = rfd::FileDialog::new().pick_folder()
                && let Err(e) = world_db
                    .to_path(save_path, DynArch::Arch64, true)
                    .context(SaveWorldDbSnafu)
            {
                self.save_err = Some(e);
            }

            #[cfg(target_arch = "wasm32")]
            {
                let mut out_bytes = Vec::new();
                match world_db
                    .write_to(&mut out_bytes, DynArch::Arch64)
                    .context(SaveWorldDbSnafu)
                {
                    Ok(()) => {
                        let ctx = ui.ctx().clone();
                        let save_status = self.save_status.clone();
                        wasm_bindgen_futures::spawn_local(async move {
                            let result =
                                wasm_bindgen_futures::JsFuture::from(world_editor_save(&out_bytes))
                                    .await;
                            let message = match result {
                                Ok(value) => value
                                    .as_string()
                                    .unwrap_or_else(|| "World saved.".to_owned()),
                                Err(error) => error
                                    .as_string()
                                    .unwrap_or_else(|| "Save failed.".to_owned()),
                            };
                            *save_status.lock().unwrap() = Some(message);
                            ctx.request_repaint();
                        });
                    }
                    Err(e) => self.save_err = Some(e),
                }
            }
        }
    }

    fn render_save_status(&self, ui: &mut egui::Ui) {
        #[cfg(target_arch = "wasm32")]
        {
            let status = world_editor_server_status();
            if !matches!(
                status.as_str(),
                "stopped" | "exited" | "not_started" | "not_managed"
            ) {
                ui.colored_label(
                    egui::Color32::LIGHT_RED,
                    format!("Cannot save unless the server is off (status: {status})."),
                );
            }
            if let Some(message) = self.save_status.lock().unwrap().as_ref() {
                let color = if message.starts_with("Save failed") {
                    egui::Color32::LIGHT_RED
                } else {
                    egui::Color32::LIGHT_GREEN
                };
                ui.colored_label(color, message);
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _ = ui;
    }

    fn render_undo_redo_buttons(&mut self, ui: &mut egui::Ui) {
        if ui
            .add_enabled(self.edit_diff_stack.can_undo(), egui::Button::new("Undo"))
            .on_hover_text("Ctrl+Z")
            .clicked()
        {
            self.undo_edit();
        }
        if ui
            .add_enabled(self.edit_diff_stack.can_redo(), egui::Button::new("Redo"))
            .on_hover_text("Ctrl+Y")
            .clicked()
        {
            self.redo_edit();
        }
    }

    fn render_reset_camera_button(&mut self, ui: &mut egui::Ui) {
        if ui.button("Reset Camera").clicked() {
            if let Some(world_db) = self.world_db.as_ref() {
                let spawn_x = world_db.main.world_v2.start_portal_pos_x;
                let spawn_y = world_db.main.world_v2.start_portal_pos_y - 1;
                let world_width_macro = world_db.main.world_v2.world_width_macro;
                let world_block_width = world_width_macro * Chunk::NUM_BLOCK_PER_ROW as u32;
                let wrapped_spawn_x = (spawn_x as f32).rem_euclid(world_block_width as f32);
                *self.camera.world_offset_mut() =
                    glam::Vec3::new(wrapped_spawn_x, spawn_y as f32, 20.0);
            } else {
                *self.camera.world_offset_mut() = glam::Vec3::new(0.0, 0.0, 20.0);
            }
        }
    }

    fn render_grid_toggle(&mut self, ui: &mut egui::Ui) {
        ui.toggle_value(&mut self.render_settings.show_grid, "Grid");
    }

    fn render_settings_toggle(&mut self, ui: &mut egui::Ui) {
        ui.toggle_value(&mut self.show_settings, "Settings");
    }

    fn render_world_info_toggle(&mut self, ui: &mut egui::Ui) {
        ui.toggle_value(&mut self.show_world_info, "Info");
    }

    fn render_mode_toggle(&mut self, ui: &mut egui::Ui) {
        if ui
            .toggle_value(&mut (self.mode == Mode::View), "View")
            .changed()
        {
            self.mode = Mode::View;
        }
        if ui
            .toggle_value(&mut (self.mode == Mode::Edit), "Edit")
            .changed()
        {
            self.mode = Mode::Edit;
        }
    }

    fn render_camera_drag_values(&mut self, ui: &mut egui::Ui) {
        ui.label("Viewport center:");
        ui.add(
            egui::DragValue::new(&mut self.camera.world_offset_mut().x)
                .speed(0.1)
                .prefix("X: "),
        );
        ui.add(
            egui::DragValue::new(&mut self.camera.world_offset_mut().y)
                .speed(0.1)
                .prefix("Y: "),
        );
        ui.add(
            egui::DragValue::new(&mut self.camera.world_offset_mut().z)
                .speed(0.1)
                .range(Camera::MAX_BLOCK_Z..=Camera::MAX_Z)
                .prefix("Dist: "),
        );
    }

    fn render_block_info(ui: &mut egui::Ui, mut block: BlockViewMut<'_>) -> bool {
        let mut update_voxel = false;
        egui::Grid::new("my_grid")
            .num_columns(3)
            .spacing([40.0, 4.0])
            .striped(true)
            .show(ui, |ui| {
                ui.label("foreground");
                ui.push_id("fg", |ui| {
                    update_voxel |= ui.add(egui::DragValue::new(block.fg_raw_mut())).changed();
                    match block.fg() {
                        Ok(mut fg_type) => {
                            if block_type_drop_menu(ui, &mut fg_type).changed() {
                                block.set_fg(fg_type);
                                update_voxel = true;
                            }
                        }
                        Err(e) => {
                            ui.weak(e.to_string());
                        }
                    };
                });
                ui.end_row();

                ui.label("background");
                ui.push_id("bg", |ui| {
                    update_voxel |= ui.add(egui::DragValue::new(block.bg_raw_mut())).changed();
                    match block.bg() {
                        Ok(mut bg_type) => {
                            if block_type_drop_menu(ui, &mut bg_type).changed() {
                                block.set_bg(bg_type);
                                update_voxel = true;
                            }
                        }
                        Err(e) => {
                            ui.weak(e.to_string());
                        }
                    };
                });
                ui.end_row();

                ui.label("content");
                ui.push_id("ct", |ui| {
                    update_voxel |= ui
                        .add(egui::DragValue::new(block.content_raw_mut()))
                        .changed();
                    match block.content() {
                        Ok(mut content_type) => {
                            if block_content_type_drop_menu(ui, &mut content_type).changed() {
                                block.set_content(content_type);
                                update_voxel = true;
                            }
                        }
                        Err(e) => {
                            ui.weak(e.to_string());
                        }
                    };
                });
                ui.end_row();

                ui.label("height")
                    .on_hover_text("The height of water/snow; not rendered here");
                ui.add(egui::DragValue::new(block.height_mut()));
                ui.end_row();

                ui.label("damage")
                    .on_hover_text("The gathering progress value");
                ui.add(egui::DragValue::new(block.damage_mut()));
                ui.end_row();

                ui.label("visibility")
                    .on_hover_text("The black fog that covers the undiscovered area");
                ui.add(egui::DragValue::new(block.visibility_mut()));
                ui.end_row();

                ui.label("brightness")
                    .on_hover_text("Blocks in cave have near-zero brightness");
                ui.add(egui::DragValue::new(block.brightness_mut()));
                ui.end_row();
            });

        update_voxel
    }

    fn render_settings_window(&mut self, ctx: &egui::Context) {
        egui::Window::new("Settings")
            .open(&mut self.show_settings)
            .show(ctx, |ui| {
                ui.label(format!("fps: {:.1}", self.fps_counter.fps()));
                ui.separator();
                ui.add(
                    egui::DragValue::new(&mut self.render_settings.light_dir.x)
                        .speed(0.1)
                        .prefix("Light Dir X: "),
                );
                ui.add(
                    egui::DragValue::new(&mut self.render_settings.light_dir.y)
                        .speed(0.1)
                        .prefix("Light Dir Y: "),
                );
                ui.add(
                    egui::DragValue::new(&mut self.render_settings.light_dir.z)
                        .speed(0.1)
                        .prefix("Light Dir Z: "),
                );
                ui.checkbox(&mut self.render_settings.enable_reflect, "Enable Reflect");
                ui.checkbox(&mut self.render_settings.enable_destruct, "Enable Destruct");
                ui.checkbox(&mut self.render_settings.enable_ssao, "Enable SSAO");
                ui.checkbox(
                    &mut self.render_settings.render_dw_item,
                    "Render Dynamic Object Icons",
                );
                ui.checkbox(
                    &mut self.render_settings.render_dw_mesh,
                    "Render Dynamic Object Meshs",
                );
                ui.checkbox(
                    &mut self.render_settings.enable_cyclic,
                    "Enable Cyclic World",
                );
                let hd_changed = ui
                    .checkbox(&mut self.render_settings.hd_textures, "HD Textures")
                    .changed();

                if hd_changed {
                    self.hd_textures_changed = true;
                }

                ui.separator();
                ui.add(
                    egui::Slider::new(&mut self.render_settings.ambient_light, 0.0..=1.0)
                        .text("Ambient Light"),
                );
                ui.add(
                    egui::Slider::new(&mut self.render_settings.shininess, 1.0..=256.0)
                        .text("Shininess"),
                );
                ui.add(
                    egui::Slider::new(&mut self.render_settings.specular_intensity, 0.0..=5.0)
                        .text("Specular Intensity"),
                );
                ui.add(
                    egui::Slider::new(&mut self.render_settings.ambient_reflect, 0.0..=1.0)
                        .text("Ambient Reflection"),
                );
                ui.add(
                    egui::Slider::new(&mut self.render_settings.min_depth_factor, 0.0..=1.0)
                        .text("Min Depth Factor"),
                );
            });
    }

    fn wrap_x(&self, mut x: f32) -> f32 {
        if self.render_settings.enable_cyclic
            && let Some(world_db) = self.world_db.as_ref()
        {
            let world_width_macro = world_db.main.world_v2.world_width_macro;
            if world_width_macro > 0 {
                let world_block_width = (world_db.main.world_v2.world_width_macro as f32)
                    * Chunk::NUM_BLOCK_PER_ROW as f32;
                x = x.rem_euclid(world_block_width);
            }
        }
        x
    }

    fn update_camera_pos(&mut self, ui: &mut egui::Ui, response: &egui::Response) {
        let multi_touch = ui.input(|input| input.multi_touch());
        let viewport_size = (
            self.world_viewport_rect.width(),
            self.world_viewport_rect.height(),
        );

        if multi_touch.is_none()
            && ((matches!(self.mode, Mode::View)
                && response.dragged_by(egui::PointerButton::Primary))
                || (matches!(self.mode, Mode::Edit)
                    && response.dragged_by(egui::PointerButton::Middle)))
            && let Some(cur_pos) = response.interact_pointer_pos()
        {
            let delta = response.drag_delta();
            let prev_pos = cur_pos - delta;

            self.camera
                .handle_drag(prev_pos.into(), cur_pos.into(), viewport_size);
        }

        if response.hovered()
            && let Some(pos) = response.hover_pos()
        {
            // scroll_y measured on platforms
            #[cfg(target_arch = "wasm32")]
            const SCROLL_Y: f32 = 90.909;

            #[cfg(not(target_arch = "wasm32"))]
            const SCROLL_Y: f32 = 40.0;

            const TARGET_SCROLL_Y: f32 = 40.0;
            const SCROLL_MULTIPLIER: f32 = TARGET_SCROLL_Y / SCROLL_Y;

            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y) * SCROLL_MULTIPLIER;
            if scroll_y.abs() > 0.0 {
                self.camera.handle_zoom(
                    (pos - self.world_viewport_rect.min).into(),
                    viewport_size,
                    scroll_y,
                );
            }
        }

        if let Some(multi_touch) = multi_touch
            && self.world_viewport_rect.contains(multi_touch.center_pos)
            && multi_touch.zoom_delta.is_finite()
            && multi_touch.zoom_delta > 0.0
            && (multi_touch.zoom_delta - 1.0).abs() > f32::EPSILON
        {
            self.camera.handle_pinch_zoom(
                (multi_touch.center_pos - self.world_viewport_rect.min).into(),
                viewport_size,
                multi_touch.zoom_delta,
            );
        }

        // Wrap camera X cyclically when cyclic mode is enabled and a world is loaded
        self.camera.world_offset_mut().x = self.wrap_x(self.camera.world_offset().x);
    }

    fn update_interaction_state(&mut self, response: &egui::Response) {
        if response.hovered()
            && let Some(pos) = response.hover_pos()
        {
            let [mut x, y] = self
                .camera
                .mouse_at(
                    (pos - self.world_viewport_rect.min).into(),
                    self.world_viewport_rect.size().into(),
                )
                .floor()
                .to_array();
            x = self.wrap_x(x);
            let hover_on_block_coord = BlockCoord::new(x as u32, y as u16).ok();

            if let Some(block_coord) = hover_on_block_coord {
                if let Some((id, chunk_coord)) = {
                    *self
                        .interaction_state
                        .hover_on_dyn_obj_id
                        .lock()
                        .expect("should lock")
                } {
                    self.interaction_state.set_hover_on_obj(chunk_coord, id);
                } else {
                    self.interaction_state.set_hover_on_block(block_coord);
                }
            } else {
                self.interaction_state.clear_hover();
            }
        }

        if matches!(self.mode, Mode::View) && response.clicked_by(egui::PointerButton::Primary) {
            self.interaction_state.copy_hover_to_select();
        }
    }

    fn update_mouse_pos(&mut self, response: &egui::Response) {
        self.mouse_pos = response.hover_pos().map(|pos| {
            ((pos - self.world_viewport_rect.min) * response.ctx.pixels_per_point()).into()
        });
    }

    fn is_chunk_loaded(&self, block_coord: BlockCoord) -> bool {
        self.world_db.as_ref().is_some_and(|world_db| {
            let chunk_coord: ChunkCoord = block_coord.into();
            world_db.chunks.chunk_at(chunk_coord).is_some()
        })
    }

    // Fills every block in the (inclusive) rectangle between `start` and `end`
    // with `data`. Returns true if at least one chunk was written to.
    // When `stroke` is given, every written block is recorded into it so the
    // whole stroke can later be pushed onto the undo stack.
    fn fill_block_rect(
        chunk_cache: &mut ChunkCache,
        world_db: &WorldDb,
        start: BlockCoord,
        end: BlockCoord,
        data: &[u8; NUM_BYTES_PER_BLOCK],
        pending: &mut EditDiff,
    ) -> bool {
        let (x0, x1) = (start.x().min(end.x()), start.x().max(end.x()));
        let (y0, y1) = (start.y().min(end.y()), start.y().max(end.y()));
        let mut written = false;
        for cx in (x0 >> 5)..=(x1 >> 5) {
            for cy in ((y0 >> 5) as u8)..=((y1 >> 5) as u8) {
                let Ok(chunk_coord) = ChunkCoord::new(cx, cy) else {
                    continue;
                };
                let bx0 = x0.max(cx << 5);
                let bx1 = x1.min((cx << 5) | 31);
                let by0 = y0.max((cy as u16) << 5);
                let by1 = y1.min(((cy as u16) << 5) | 31);
                {
                    let Some(chunk) = chunk_cache.get_chunk_mut(chunk_coord, world_db) else {
                        continue;
                    };
                    let mut chunk_view_mut = chunk.view_mut();
                    for x in bx0..=bx1 {
                        for y in by0..=by1 {
                            let chunk_block_coord =
                                ChunkBlockCoord::new((x & 31) as u8, (y & 31) as u8)
                                    .expect("masked coord is always in range");
                            let mut block = chunk_view_mut.block_at_mut(chunk_block_coord);
                            let pos =
                                BlockCoord::new(x, y).expect("coord is within a valid block range");
                            pending.record_block(pos, block.to_owned(), *data);
                            *block.as_mut_bytes() = *data;
                        }
                    }
                }
                chunk_cache.mark_voxel_outdated(chunk_coord);
                written = true;
            }
        }
        written
    }

    fn handle_edit_mode_input(&mut self, response: &egui::Response) {
        if matches!(self.mode, Mode::Edit)
            && let Some(world_db) = self.world_db.as_mut()
        {
            match self.edit_mode_settings.target {
                EditDrawTarget::Block => {
                    let hover_block = match self.interaction_state.hover {
                        Some(InteractionTarget::Block(coord)) => Some(coord),
                        _ => None,
                    };

                    if let Some(block_coord) = hover_block
                        && response.clicked_by(egui::PointerButton::Middle)
                        && let Some(chunk) =
                            self.chunk_cache.get_chunk_mut(block_coord.into(), world_db)
                    {
                        let chunk_view = chunk.view();
                        let chunk_block_coord: ChunkBlockCoord = block_coord.into();
                        let block_view = chunk_view.block_at(chunk_block_coord);
                        self.edit_mode_settings.block =
                            BlockData::from_bytes(*block_view.as_bytes());
                    }

                    let (primary_bytes, secondary_bytes) = match self.edit_mode_settings.action {
                        EditAction::Draw => (
                            self.edit_mode_settings.block.as_bytes(),
                            self.edit_mode_settings.erase_block.as_bytes(),
                        ),
                        EditAction::Erase => (
                            self.edit_mode_settings.erase_block.as_bytes(),
                            self.edit_mode_settings.block.as_bytes(),
                        ),
                    };

                    let mut recorded = false;
                    match self.edit_mode_settings.shape {
                        EditDrawShape::Pen => {
                            let Some(block_coord) = hover_block else {
                                return;
                            };
                            for (button, bytes) in [
                                (egui::PointerButton::Primary, primary_bytes),
                                (egui::PointerButton::Secondary, secondary_bytes),
                            ] {
                                let paint = response.clicked_by(button)
                                    || response.drag_started_by(button)
                                    || response.dragged_by(button);
                                let wrote = paint
                                    && Self::fill_block_rect(
                                        &mut self.chunk_cache,
                                        world_db,
                                        block_coord,
                                        block_coord,
                                        bytes,
                                        &mut self.edit_pending,
                                    );
                                recorded |= wrote;
                                if paint && !wrote {
                                    self.notice = Some((
                                        "This chunk isn't loaded yet. Load the chunk before editing it."
                                            .to_owned(),
                                        response.ctx.input(|i| i.time),
                                    ));
                                }
                            }
                        }
                        EditDrawShape::Rect => {
                            for (button, bytes, rect_start) in [
                                (
                                    egui::PointerButton::Primary,
                                    primary_bytes,
                                    &mut self.edit_rect_drag_primary,
                                ),
                                (
                                    egui::PointerButton::Secondary,
                                    secondary_bytes,
                                    &mut self.edit_rect_drag_secondary,
                                ),
                            ] {
                                let button_down =
                                    response.ctx.input(|i| i.pointer.button_down(button));
                                let paint =
                                    response.drag_started_by(button) || response.clicked_by(button);
                                if paint && let Some(start) = hover_block {
                                    *rect_start = Some(start);
                                    let wrote = Self::fill_block_rect(
                                        &mut self.chunk_cache,
                                        world_db,
                                        start,
                                        start,
                                        bytes,
                                        &mut self.edit_pending,
                                    );
                                    recorded |= wrote;
                                    if !wrote {
                                        self.notice = Some((
                                            "This chunk isn't loaded yet. Load the chunk before editing it."
                                                .to_owned(),
                                            response.ctx.input(|i| i.time),
                                        ));
                                    }
                                }
                                match (*rect_start, hover_block) {
                                    (Some(start), Some(end)) if button_down => {
                                        recorded |= Self::fill_block_rect(
                                            &mut self.chunk_cache,
                                            world_db,
                                            start,
                                            end,
                                            bytes,
                                            &mut self.edit_pending,
                                        );
                                    }
                                    (Some(_), _) => *rect_start = None,
                                    (None, _) => {}
                                }
                            }
                        }
                    }
                    if recorded {
                        self.edit_pending_last_change = response.ctx.input(|i| i.time);
                    }
                }
                EditDrawTarget::DwObj => {
                    let dw = &mut world_db.dw;
                    let action = self.edit_mode_settings.action;
                    for (button, do_draw) in [
                        (egui::PointerButton::Primary, action == EditAction::Draw),
                        (egui::PointerButton::Secondary, action == EditAction::Erase),
                    ] {
                        if !response.clicked_by(button) {
                            continue;
                        }
                        if do_draw {
                            match self.interaction_state.hover {
                                Some(InteractionTarget::DynamicObject { .. }) => {
                                    self.interaction_state.copy_hover_to_select();
                                }
                                Some(InteractionTarget::Block(_)) | None => {
                                    if let Some(pos) = response.hover_pos()
                                        && let [x, y] = self
                                            .camera
                                            .mouse_at(
                                                (pos - self.world_viewport_rect.min).into(),
                                                self.world_viewport_rect.size().into(),
                                            )
                                            .to_array()
                                        && let Ok(block_coord) =
                                            BlockCoord::new(x.floor() as u32, y.floor() as u16)
                                    {
                                        let entry = dw.entry(block_coord);
                                        let chunk_dyn_objs =
                                            entry.or_insert_with(ChunkDynamicObjects::default);
                                        let mut dyn_obj = self.edit_mode_settings.dyn_obj.clone();
                                        match self.edit_mode_settings.dyn_obj_snap {
                                            true => {
                                                dyn_obj.set_pos((block_coord.x(), block_coord.y()));
                                            }
                                            false => dyn_obj.set_float_pos([x, y]),
                                        }
                                        dyn_obj.set_unique_id(
                                            world_db.main.dynamic_world_v2.new_unique_id(),
                                        );
                                        // TODO: it's not clear if we should reuse AnyDynamicObject for both item and edit mode
                                        // e.g. no item can ever hold "gatherBlock" object
                                        // potentially need a dedicated type, for now we stick to AnyDynamicObject
                                        let index =
                                            chunk_dyn_objs.insert_at(usize::MAX, dyn_obj.clone());
                                        let op_chunk: ChunkCoord = block_coord.into();
                                        self.edit_pending.record_dw_op(DwOp::Insert {
                                            chunk: op_chunk,
                                            index,
                                            obj: dyn_obj,
                                        });
                                        self.edit_pending_last_change =
                                            response.ctx.input(|i| i.time);
                                        self.chunk_cache.mark_mesh_outdated(block_coord);
                                    }
                                }
                            }
                        } else if let Some(InteractionTarget::DynamicObject { chunk_coord, id }) =
                            self.interaction_state.hover
                            && let ObjectType::DynamicObject(dyn_obj_ty) = id.obj_type
                        {
                            let removed_obj = dw
                                .chunk_at(chunk_coord)
                                .and_then(|c| c.get(dyn_obj_ty, id.index))
                                .map(|r| r.to_owned());
                            if let Some(chunk_dyn_objs) = dw.chunk_at_mut(chunk_coord) {
                                chunk_dyn_objs.remove(dyn_obj_ty, id.index);
                            }
                            if let Some(obj) = removed_obj {
                                self.edit_pending.record_dw_op(DwOp::Remove {
                                    chunk: chunk_coord,
                                    index: id.index,
                                    obj,
                                });
                                self.edit_pending_last_change = response.ctx.input(|i| i.time);
                            }
                            self.chunk_cache.mark_mesh_outdated(chunk_coord);
                            self.interaction_state.clear_hover();

                            if let Some(InteractionTarget::DynamicObject {
                                chunk_coord: selected_chunk_coord,
                                id: selected_id,
                            }) = self.interaction_state.select
                                && selected_chunk_coord == chunk_coord
                            {
                                match id.index.cmp(&selected_id.index) {
                                    std::cmp::Ordering::Less => {
                                        self.interaction_state.set_select(Some(
                                            InteractionTarget::DynamicObject {
                                                chunk_coord,
                                                id: DwChunkObjId {
                                                    obj_type: ObjectType::DynamicObject(dyn_obj_ty),
                                                    index: selected_id.index - 1,
                                                },
                                            },
                                        ));
                                    }
                                    std::cmp::Ordering::Equal => {
                                        self.interaction_state.set_select(None);
                                    }
                                    std::cmp::Ordering::Greater => {}
                                }
                            }
                        }
                    }

                    if let Some(InteractionTarget::DynamicObject { chunk_coord, id }) =
                        self.interaction_state.hover
                        && let ObjectType::DynamicObject(dyn_obj_ty) = id.obj_type
                        && response.clicked_by(egui::PointerButton::Middle)
                        && let Some(chunk_dyn_objs) = dw.chunk_at(chunk_coord)
                        && let Some(any_dyn_obj_ref) = chunk_dyn_objs.get(dyn_obj_ty, id.index)
                    {
                        self.edit_mode_settings.dyn_obj = any_dyn_obj_ref.to_owned();
                    }
                }
            }

            // A stroke (mouse button down -> up) is finished once no edit button
            // is held anymore; push it onto the undo stack as a single diff.
            let primary_down = response
                .ctx
                .input(|i| i.pointer.button_down(egui::PointerButton::Primary));
            let secondary_down = response
                .ctx
                .input(|i| i.pointer.button_down(egui::PointerButton::Secondary));
            if !primary_down && !secondary_down {
                self.flush_edit_pending();
            }
        }
    }

    fn flush_edit_pending(&mut self) {
        if self.edit_pending.is_empty() {
            return;
        }
        if self.world_db.is_some() {
            let pending = std::mem::take(&mut self.edit_pending);
            self.edit_diff_stack.push(pending);
        } else {
            self.edit_pending = EditDiff::default();
        }
    }

    fn undo_edit(&mut self) {
        self.flush_edit_pending();
        if let Some(world_db) = self.world_db.as_mut() {
            let mut state = BlockEditState {
                chunk_cache: &mut self.chunk_cache,
                world_db,
            };
            self.edit_diff_stack.undo(&mut state);
            self.blockheads_gpu_dirty = true;
        }
    }

    fn redo_edit(&mut self) {
        self.flush_edit_pending();
        if let Some(world_db) = self.world_db.as_mut() {
            let mut state = BlockEditState {
                chunk_cache: &mut self.chunk_cache,
                world_db,
            };
            self.edit_diff_stack.redo(&mut state);
            self.blockheads_gpu_dirty = true;
        }
    }

    fn handle_edit_shortcuts(&mut self, ctx: &egui::Context) {
        let undo = ctx.input(|i| i.key_pressed(egui::Key::Z) && i.modifiers.command);
        let redo = ctx.input(|i| i.key_pressed(egui::Key::Y) && i.modifiers.command);
        if undo {
            self.undo_edit();
        } else if redo {
            self.redo_edit();
        }
    }

    fn update_outdated_voxel_mesh(&mut self, frame: &eframe::Frame) {
        if let Some(state) = frame.wgpu_render_state() {
            // Handle HD texture changes
            if self.hd_textures_changed {
                let mut write_renderer = state.renderer.write();
                let r = write_renderer
                    .callback_resources
                    .get_mut::<RenderResources>()
                    .expect("should have render resources");
                r.recreate_with_hd_textures(
                    &state.device,
                    &state.queue,
                    self.render_settings.hd_textures,
                );
                self.hd_textures_changed = false;
            }

            let read_renderer = state.renderer.read();
            let r = read_renderer
                .callback_resources
                .get::<RenderResources>()
                .expect("should have render resources");
            self.chunk_cache.update_voxels(&state.queue, r.voxel_tex());
            if let Some(world_db) = self.world_db.as_mut() {
                self.chunk_cache
                    .update_meshes(&state.device, &mut world_db.dw, &mut self.dw_buf);
            }
            if self.blockheads_gpu_dirty
                && let Some(world_db) = self.world_db.as_ref()
            {
                self.dw_buf
                    .set_blockheads(&state.device, &world_db.main.blockheads);
                self.blockheads_gpu_dirty = false;
            }
        }
    }

    fn render_3d_viewport(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        let available_size = ui.available_size();
        let (rect, response) =
            ui.allocate_exact_size(available_size, egui::Sense::click_and_drag());

        self.world_viewport_rect = rect;
        self.camera.set_aspect(rect.aspect_ratio());

        self.update_mouse_pos(&response);
        self.update_interaction_state(&response);
        self.update_camera_pos(ui, &response);
        self.handle_edit_mode_input(&response);

        self.update_outdated_voxel_mesh(frame);

        let [min_coords, max_coords] = self.camera.visible_world_region_2d(rect.size().into());
        let center = self.camera.world_offset().xy();
        const MAX_DIST: f32 = 48.0;

        let min_x = min_coords.x.max(center.x - MAX_DIST);
        let min_y = min_coords.y.max(center.y - MAX_DIST).max(0.0);
        let max_x = max_coords.x.min(center.x + MAX_DIST);
        let max_y = max_coords.y.min(center.y + MAX_DIST).min(1024.0);

        let chunk_width_f32 = Chunk::NUM_BLOCK_PER_ROW as f32;

        let chunk_min_y = (min_y / chunk_width_f32).floor() as u8;
        let chunk_max_y = (max_y / chunk_width_f32).ceil() as u8;

        let world_width_macro = self
            .world_db
            .as_ref()
            .and_then(|db| Pow2::new(db.main.world_v2.world_width_macro));
        let is_cyclic = self.render_settings.enable_cyclic;

        enum ChunkXIter {
            Cyclic {
                start: u32,
                i: u32,
                end: u32,
                width: Pow2<u32>,
            },
            Linear {
                i: u32,
                end: u32,
            },
        }

        impl Iterator for ChunkXIter {
            type Item = u32;

            fn next(&mut self) -> Option<Self::Item> {
                let (val, current) = match self {
                    ChunkXIter::Cyclic {
                        start,
                        end,
                        i,
                        width,
                    } => ((*i < *end).then_some((*start + *i).fast_rem(*width)), i),
                    ChunkXIter::Linear { i: current, end } => {
                        ((*current < *end).then_some(*current), current)
                    }
                };
                *current += 1;
                val
            }
        }

        let x_iter = if is_cyclic && let Some(width) = world_width_macro {
            let span_x = max_x - min_x;
            let world_block_width = (*width * Chunk::NUM_BLOCK_PER_ROW as u32) as f32;

            let start_x_wrapped = min_x.rem_euclid(world_block_width);
            let start_chunk_x = (start_x_wrapped / chunk_width_f32).floor() as u32;
            let num_chunks_x =
                ((start_x_wrapped % chunk_width_f32 + span_x) / chunk_width_f32).ceil() as u32;

            ChunkXIter::Cyclic {
                start: start_chunk_x,
                end: num_chunks_x,
                i: 0,
                width,
            }
        } else {
            let min_x = min_x.max(0.0);
            let chunk_min_x = (min_x / chunk_width_f32).floor() as u32;
            let mut chunk_max_x = (max_x / chunk_width_f32).ceil() as u32;

            if let Some(width) = world_width_macro {
                chunk_max_x = chunk_max_x.min(*width);
            }

            ChunkXIter::Linear {
                i: chunk_min_x,
                end: chunk_max_x,
            }
        };

        let mut dw_chunks = Vec::new();
        for x in x_iter {
            for y in chunk_min_y..chunk_max_y {
                if let Some(chunk_buf) = self.dw_buf.get_chunk(ChunkCoord::new(x, y).unwrap()) {
                    dw_chunks.push(chunk_buf.clone()); // chunk_buf is cheap to clone
                }
            }
        }
        let blockhead_instances = self.dw_buf.get_blockhead_instances();

        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            Render3dCallback {
                camera_uniform: self.camera.uniform(),
                dw_chunks,
                blockhead_instances,
                selected_block_coord_uniform: self.interaction_state.selected_block_gpu.uniform(),
                hover_on_block_coord_uniform: self.interaction_state.hover_on_block_gpu.uniform(),
                hover_on_id_uniform: self.interaction_state.hover_on_id_uniform(),
                selected_id_uniform: self.interaction_state.selected_id_uniform(),
                mouse_physical_pos: self.mouse_pos,
                world_viewport_rect: self.world_viewport_rect,
                render_settings: self.render_settings,
            },
        ));

        if let Some(InteractionTarget::Block(block_coord)) = self.interaction_state.hover
            && !self.is_chunk_loaded(block_coord)
            && let Some(pos) = response.hover_pos()
        {
            ui.painter().text(
                pos + egui::vec2(14.0, -14.0),
                egui::Align2::LEFT_BOTTOM,
                "Chunk not loaded",
                egui::FontId::proportional(14.0),
                egui::Color32::YELLOW,
            );
        }
    }

    fn render_error_windows(&mut self, ctx: &egui::Context) {
        if let Some(e) = self.load_err.as_ref() {
            let mut open = true;
            egui::Window::new("Failed to load world")
                .open(&mut open)
                .resizable(false)
                .show(ctx, |ui| {
                    let e = snafu::Report::from_error(e);
                    ui.heading("Error message");
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.label(format!("{}", e));
                    });
                });
            if !open {
                self.load_err = None;
            }
        }

        if let Some(e) = self.save_err.as_ref() {
            let mut open = true;
            egui::Window::new("Failed to save world")
                .open(&mut open)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.heading("Error message");
                    ui.label(e.to_string());
                });
            if !open {
                self.save_err = None;
            }
        }
    }

    fn try_read_id(&self, frame: &eframe::Frame) {
        if let Some(state) = frame.wgpu_render_state() {
            let read_renderer = state.renderer.read();
            if let Some(r) = read_renderer.callback_resources.get::<RenderResources>() {
                r.try_read_id();
            }
        }
    }

    fn render_selected_block_info_window(&mut self, egui_ctx: &egui::Context) {
        let mut open = true;
        if let Some(InteractionTarget::Block(selected_block_coord)) = self.interaction_state.select
            && let Some(world_db) = self.world_db.as_ref()
            && let chunk_coord = selected_block_coord.into()
            && let Some(selected_chunk) = self.chunk_cache.get_chunk_mut(chunk_coord, world_db)
        {
            let mut update_voxel = false;
            egui::Window::new(format!("Selected Block in Chunk {}", chunk_coord))
                .id("selected_dynamic_obj_info".into())
                .open(&mut open)
                .show(egui_ctx, |ui| {
                    let mut chunk_view_mut = selected_chunk.view_mut();
                    let prev_bytes = {
                        let block_view = chunk_view_mut.block_at_mut(selected_block_coord);
                        *block_view.as_bytes()
                    };
                    ui.separator();
                    ui.heading(format!(
                        "Block {}, {}",
                        selected_block_coord.x(),
                        selected_block_coord.y(),
                    ));
                    update_voxel = Self::render_block_info(
                        ui,
                        chunk_view_mut.block_at_mut(selected_block_coord),
                    );
                    let next_bytes = {
                        let block_view = chunk_view_mut.block_at_mut(selected_block_coord);
                        *block_view.as_bytes()
                    };
                    if next_bytes != prev_bytes {
                        self.edit_pending.record_block(
                            selected_block_coord,
                            BlockBytes::new(prev_bytes),
                            next_bytes,
                        );
                        self.edit_pending_last_change = egui_ctx.input(|i| i.time);
                    }
                });
            if update_voxel {
                self.chunk_cache.mark_voxel_outdated(chunk_coord);
            }
        }
        if !open {
            self.interaction_state.set_select(None);
        }
    }

    fn render_selected_dyn_obj_info_window(
        &mut self,
        egui_ctx: &egui::Context,
        frame: &mut eframe::Frame,
    ) {
        if let Some(InteractionTarget::DynamicObject { chunk_coord, id }) =
            self.interaction_state.select
            && let Some(world_db) = self.world_db.as_mut()
        {
            let before_dyn_obj = match id.obj_type {
                ObjectType::DynamicObject(dyn_obj_ty) => world_db
                    .dw
                    .chunk_at(chunk_coord)
                    .and_then(|c| c.get(dyn_obj_ty, id.index))
                    .map(|r| r.to_owned()),
                ObjectType::Blockhead => None,
            };
            let before_blockhead = match id.obj_type {
                ObjectType::Blockhead => world_db.main.blockheads.get(id.index).cloned(),
                ObjectType::DynamicObject(_) => None,
            };
            let dw = &mut world_db.dw;

            fn draw_window<T: InfoUi>(
                title: &str,
                t: Option<&mut T>,
                ctx: (&egui::Context, DwUiContext),
            ) -> Option<(DwUiContext, bool)> {
                let (egui_ctx, mut context) = ctx;
                let mut open = true;
                if let Some(t) = t {
                    egui::Window::new(title)
                        .id("selected_dynamic_obj_info".into())
                        .open(&mut open)
                        .show(egui_ctx, |ui| {
                            egui::ScrollArea::both().show(ui, |ui| {
                                t.info(ui, &mut context);
                            });
                        });
                }
                Some((context, open))
            }

            fn draw_dyn_obj_window(
                dyn_obj_type: DynamicObjectType,
                index: usize,
                dw_chunk: &mut ChunkDynamicObjects,
                ctx: (&egui::Context, DwUiContext),
            ) -> Option<(DwUiContext, bool)> {
                use DynamicObjectType::*;
                let title: &'static str = dyn_obj_type.into();
                match dyn_obj_type {
                    AppleTree => draw_window(title, dw_chunk.apple_tree.get_mut(index), ctx),
                    MapleTree => draw_window(title, dw_chunk.maple_tree.get_mut(index), ctx),
                    MangoTree => draw_window(title, dw_chunk.mango_tree.get_mut(index), ctx),
                    PineTree => draw_window(title, dw_chunk.pine_tree.get_mut(index), ctx),
                    CactusTree => draw_window(title, dw_chunk.cactus_tree.get_mut(index), ctx),
                    CoconutTree => draw_window(title, dw_chunk.coconut_tree.get_mut(index), ctx),
                    OrangeTree => draw_window(title, dw_chunk.orange_tree.get_mut(index), ctx),
                    CherryTree => draw_window(title, dw_chunk.cherry_tree.get_mut(index), ctx),
                    CoffeeTree => draw_window(title, dw_chunk.coffee_tree.get_mut(index), ctx),
                    FlaxPlant => draw_window(title, dw_chunk.flax_plant.get_mut(index), ctx),
                    SunflowerPlant => {
                        draw_window(title, dw_chunk.sunflower_plant.get_mut(index), ctx)
                    }
                    CornPlant => draw_window(title, dw_chunk.corn_plant.get_mut(index), ctx),
                    Dodo => draw_window(title, dw_chunk.dodo.get_mut(index), ctx),
                    DroppedItem => draw_window(title, dw_chunk.dropped_item.get_mut(index), ctx),
                    Fire => draw_window(title, dw_chunk.fire.get_mut(index), ctx),
                    Torch => draw_window(title, dw_chunk.torch.get_mut(index), ctx),
                    GlowBlock => draw_window(title, dw_chunk.glow_block.get_mut(index), ctx),
                    Ladder => draw_window(title, dw_chunk.ladder.get_mut(index), ctx),
                    Door => draw_window(title, dw_chunk.door.get_mut(index), ctx),
                    // ArtificialLight => {}
                    Bed => draw_window(title, dw_chunk.bed.get_mut(index), ctx),
                    DropBear => draw_window(title, dw_chunk.dropbear.get_mut(index), ctx),
                    GatherBlock => draw_window(title, dw_chunk.gather_block.get_mut(index), ctx),
                    CarrotPlant => draw_window(title, dw_chunk.carrot_plant.get_mut(index), ctx),
                    Donkey => draw_window(title, dw_chunk.donkey.get_mut(index), ctx),
                    Egg => draw_window(title, dw_chunk.egg.get_mut(index), ctx),
                    Window => draw_window(title, dw_chunk.window.get_mut(index), ctx),
                    Boat => draw_window(title, dw_chunk.boat.get_mut(index), ctx),
                    ChilliPlant => draw_window(title, dw_chunk.chilli_plant.get_mut(index), ctx),
                    KelpPlant => draw_window(title, dw_chunk.kelp_plant.get_mut(index), ctx),
                    ClownFish => draw_window(title, dw_chunk.clown_fish.get_mut(index), ctx),
                    Shark => draw_window(title, dw_chunk.shark.get_mut(index), ctx),
                    LimeTree => draw_window(title, dw_chunk.lime_tree.get_mut(index), ctx),
                    Wire => draw_window(title, dw_chunk.wire.get_mut(index), ctx),
                    CaveTroll => draw_window(title, dw_chunk.cave_troll.get_mut(index), ctx),
                    Rail => draw_window(title, dw_chunk.rail.get_mut(index), ctx),
                    HandCar => draw_window(title, dw_chunk.hand_car.get_mut(index), ctx),
                    SteamLocomotive => {
                        draw_window(title, dw_chunk.steam_locomotive.get_mut(index), ctx)
                    }
                    FreightCar => draw_window(title, dw_chunk.freight_car.get_mut(index), ctx),
                    PassengerCar => draw_window(title, dw_chunk.passenger_car.get_mut(index), ctx),
                    Workbench => draw_window(title, dw_chunk.workbench.get_mut(index), ctx),
                    Chest => draw_window(title, dw_chunk.chest.get_mut(index), ctx),
                    Sign => draw_window(title, dw_chunk.sign.get_mut(index), ctx),
                    TradingPost => draw_window(title, dw_chunk.trading_post.get_mut(index), ctx),
                    TrainStation => draw_window(title, dw_chunk.train_station.get_mut(index), ctx),
                    TradePortal => draw_window(title, dw_chunk.trade_portal.get_mut(index), ctx),
                    Scorpion => draw_window(title, dw_chunk.scorpion.get_mut(index), ctx),
                    Painting => draw_window(title, dw_chunk.painting.get_mut(index), ctx),
                    Column => draw_window(title, dw_chunk.column.get_mut(index), ctx),
                    Stairs => draw_window(title, dw_chunk.stairs.get_mut(index), ctx),
                    ElevatorMotor => {
                        draw_window(title, dw_chunk.elevator_motor.get_mut(index), ctx)
                    }
                    ElevatorShaft => {
                        draw_window(title, dw_chunk.elevator_shaft.get_mut(index), ctx)
                    }
                    GemTree => draw_window(title, dw_chunk.gem_tree.get_mut(index), ctx),
                    VinePlant => draw_window(title, dw_chunk.vine_plant.get_mut(index), ctx),
                    TulipPlant => draw_window(title, dw_chunk.tulip_plant.get_mut(index), ctx),
                    OwnershipSign => {
                        draw_window(title, dw_chunk.ownership_sign.get_mut(index), ctx)
                    }
                    WheatPlant => draw_window(title, dw_chunk.wheat_plant.get_mut(index), ctx),
                    TomatoPlant => draw_window(title, dw_chunk.tomato_plant.get_mut(index), ctx),
                    Yak => draw_window(title, dw_chunk.yak.get_mut(index), ctx),
                    Mirror => draw_window(title, dw_chunk.mirror.get_mut(index), ctx),
                    _ => None,
                }
            }

            let context = DwUiContext::new(
                world_db.main.world_v2.world_width_macro * Chunk::NUM_BLOCK_PER_ROW as u32,
                self.render_settings.enable_cyclic,
                ObjFlags::default(),
                world_db.main.dynamic_world_v2.dynamic_object_id_count,
            );
            let ctx = (egui_ctx, context);
            let draw_result = match id.obj_type {
                ObjectType::DynamicObject(dyn_obj_type) => {
                    dw.chunk_at_mut(chunk_coord).and_then(|dw_chunk| {
                        draw_dyn_obj_window(dyn_obj_type, id.index, dw_chunk, ctx)
                    })
                }
                ObjectType::Blockhead => {
                    draw_window("Blockhead", world_db.main.blockheads.get_mut(id.index), ctx)
                }
            };
            if let Some((dw_ctx, open)) = draw_result {
                if !open {
                    self.interaction_state.select = None;
                }

                let mut move_dyn_obj =
                    |x: f32,
                     y: f32,
                     chunk_coord: ChunkCoord,
                     dyn_obj_ty: DynamicObjectType,
                     index: usize,
                     dw: &mut DynamicWorld| {
                        if let Ok(dst_coord) = BlockCoord::new(x as u32, y as u16)
                            && let (dst_chunk_coord, _) = dst_coord.decompose()
                            && dst_chunk_coord != chunk_coord
                        {
                            let new_i =
                                dw.move_element(chunk_coord, dst_chunk_coord, dyn_obj_ty, index);
                            if let Some(new_i) = new_i {
                                self.interaction_state.select =
                                    Some(InteractionTarget::DynamicObject {
                                        chunk_coord: dst_chunk_coord,
                                        id: DwChunkObjId::from_dyn_obj(dyn_obj_ty, new_i),
                                    });
                            }
                            self.chunk_cache.mark_mesh_outdated(dst_chunk_coord);
                        }
                    };
                let flags = dw_ctx.flags;
                // handle obj move & dst chunk re-render
                if let Some((x, y)) = flags.pos_changed_to {
                    match id.obj_type {
                        ObjectType::DynamicObject(dyn_obj_ty) => {
                            move_dyn_obj(x, y, chunk_coord, dyn_obj_ty, id.index, dw);
                        }
                        ObjectType::Blockhead => {
                            if let Some(blockhead) = world_db.main.blockheads.get_mut(id.index) {
                                blockhead.float_pos = [x, y];
                            }
                            if let Some(state) = frame.wgpu_render_state() {
                                self.dw_buf
                                    .set_blockheads(&state.device, &world_db.main.blockheads);
                            }
                        }
                    }
                }
                if flags.rebuild_mesh {
                    self.chunk_cache.mark_mesh_outdated(chunk_coord);
                }

                world_db.main.dynamic_world_v2.dynamic_object_id_count = dw_ctx.num_dw_objs;
            }

            // Record value edits made through the info window so they can be
            // undone/redone. `before_*` were captured before the window drew.
            match id.obj_type {
                ObjectType::DynamicObject(dyn_obj_ty) => {
                    if let Some(before) = before_dyn_obj {
                        let after = match self.interaction_state.select {
                            Some(InteractionTarget::DynamicObject {
                                chunk_coord: new_chunk,
                                id: new_id,
                            }) if new_id.obj_type == ObjectType::DynamicObject(dyn_obj_ty) => {
                                world_db
                                    .dw
                                    .chunk_at(new_chunk)
                                    .and_then(|c| c.get(dyn_obj_ty, new_id.index))
                                    .map(|r| (new_chunk, new_id.index, r.to_owned()))
                            }
                            _ => world_db
                                .dw
                                .chunk_at(chunk_coord)
                                .and_then(|c| c.get(dyn_obj_ty, id.index))
                                .map(|r| (chunk_coord, id.index, r.to_owned())),
                        };
                        if let Some((new_chunk, new_index, after_obj)) = after {
                            if (new_chunk, new_index) != (chunk_coord, id.index) {
                                self.edit_pending.record_dw_op(DwOp::Remove {
                                    chunk: chunk_coord,
                                    index: id.index,
                                    obj: before,
                                });
                                self.edit_pending.record_dw_op(DwOp::Insert {
                                    chunk: new_chunk,
                                    index: new_index,
                                    obj: after_obj,
                                });
                                self.edit_pending_last_change = egui_ctx.input(|i| i.time);
                            } else if after_obj != before {
                                self.edit_pending.record_dw_set(
                                    chunk_coord,
                                    id.index,
                                    before,
                                    after_obj,
                                );
                                self.edit_pending_last_change = egui_ctx.input(|i| i.time);
                            }
                        }
                    }
                }
                ObjectType::Blockhead => {
                    if let Some(before) = before_blockhead
                        && let Some(after) = world_db.main.blockheads.get(id.index).cloned()
                        && after != before
                    {
                        self.edit_pending.record_blockhead(id.index, before, after);
                        self.edit_pending_last_change = egui_ctx.input(|i| i.time);
                        self.blockheads_gpu_dirty = true;
                    }
                }
            }
        }
    }

    // helper function for the edit mode
    fn render_block_slot(ui: &mut egui::Ui, title: &str, id: &str, block: &mut BlockData) {
        ui.vertical(|ui| {
            ui.heading(title);
            ui.push_id(id, |ui| {
                Self::render_block_info(ui, block.view_mut());
            });
        });
    }

    fn render_edit_mode_window(&mut self, ctx: &egui::Context) {
        egui::Window::new("Edit Mode Settings")
            .id("edit_mode_settings_window".into())
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::Vec2::splat(-10.0))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(
                        &mut self.edit_mode_settings.target,
                        EditDrawTarget::Block,
                        "Block",
                    );
                    ui.selectable_value(
                        &mut self.edit_mode_settings.target,
                        EditDrawTarget::DwObj,
                        "Dynamic Object",
                    );
                });

                ui.horizontal(|ui| {
                    ui.selectable_value(
                        &mut self.edit_mode_settings.action,
                        EditAction::Draw,
                        "Draw",
                    );
                    ui.selectable_value(
                        &mut self.edit_mode_settings.action,
                        EditAction::Erase,
                        "Erase",
                    );
                });

                ui.separator();

                match self.edit_mode_settings.target {
                    EditDrawTarget::Block => {
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.edit_mode_settings.shape,
                                EditDrawShape::Pen,
                                "Pen",
                            );
                            ui.selectable_value(
                                &mut self.edit_mode_settings.shape,
                                EditDrawShape::Rect,
                                "Rect",
                            );
                        });
                        ui.separator();
                        Self::render_block_slot(
                            ui,
                            "Block",
                            "block",
                            &mut self.edit_mode_settings.block,
                        );
                    }
                    EditDrawTarget::DwObj => {
                        ui.checkbox(&mut self.edit_mode_settings.dyn_obj_snap, "Snap to Blocks");

                        self.edit_mode_settings
                            .dyn_obj
                            .info(ui, &mut DwUiContext::default());
                    }
                };
            });
    }

    fn render_notice_window(&mut self, ctx: &egui::Context) {
        if let Some((_, timestamp)) = self.notice {
            let now = ctx.input(|i| i.time);
            if now - timestamp > 4.0 {
                self.notice = None;
            }
        }
        if let Some((message, _)) = &self.notice {
            egui::Window::new("Notice")
                .id("notice_window".into())
                .collapsible(false)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.label(message);
                });
        }
    }

    fn render_world_info_window(&mut self, ctx: &egui::Context) {
        if let Some(world_db) = self.world_db.as_mut() {
            let prev_world_v2 = world_db.main.world_v2.clone();
            let prev_dynamic_world_v2 = world_db.main.dynamic_world_v2.clone();
            let mut context = DwUiContext::default();
            egui::Window::new("World Info")
                .id("world_info_window".into())
                .open(&mut self.show_world_info)
                .show(ctx, |ui| {
                    egui::ScrollArea::both().show(ui, |ui| {
                        world_db.main.world_v2.info(ui, &mut context);
                        ui.separator();
                        world_db.main.dynamic_world_v2.info(ui, &mut context);
                    });
                });
            if world_db.main.world_v2 != prev_world_v2 {
                self.edit_pending
                    .record_world_v2(prev_world_v2, world_db.main.world_v2.clone());
                self.edit_pending_last_change = ctx.input(|i| i.time);
            }
            if world_db.main.dynamic_world_v2 != prev_dynamic_world_v2 {
                self.edit_pending.record_dynamic_world_v2(
                    prev_dynamic_world_v2,
                    world_db.main.dynamic_world_v2.clone(),
                );
                self.edit_pending_last_change = ctx.input(|i| i.time);
            }
        }
    }
}

impl eframe::App for EditorApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.try_read_id(frame);
        self.fps_counter.update(ctx.input(|i| i.time));
        self.handle_edit_shortcuts(ctx);
        self.is_mobile = ctx.input(|i| i.content_rect().width() < 700.0);

        egui::TopBottomPanel::new(egui::panel::TopBottomSide::Top, "menu").show(ctx, |ui| {
            self.render_menu_bar(ui, frame);
        });

        self.render_settings_window(ctx);
        self.render_world_info_window(ctx);
        self.render_error_windows(ctx);
        self.render_notice_window(ctx);
        self.render_selected_block_info_window(ctx);
        self.render_selected_dyn_obj_info_window(ctx, frame);
        if self.mode == Mode::Edit {
            self.render_edit_mode_window(ctx);
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::default().inner_margin(0.0))
            .show(ctx, |ui| {
                self.render_3d_viewport(ui, frame);
            });

        // Commit trickling info-window edits once the user pauses; edit-mode
        // strokes are flushed by `handle_edit_mode_input` on button release.
        let now = ctx.input(|i| i.time);
        let buttons_down = ctx.input(|i| {
            i.pointer.button_down(egui::PointerButton::Primary)
                || i.pointer.button_down(egui::PointerButton::Secondary)
        });
        if !buttons_down && now - self.edit_pending_last_change > 0.5 {
            self.flush_edit_pending();
        }
    }
}
