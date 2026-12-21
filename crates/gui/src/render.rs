use super::gpu::{
    CameraUniform, GpuCoordUniform, RenderSettings, Texture, VoxelType,
    dw::{
        DwChunkBuf, DwChunkObjId, DwChunkObjIdUniform, DwIconVertex, DwItemInstanceRaw, DwVertex,
    },
    voxel_util,
};
use eframe::{egui, egui_wgpu, wgpu};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use the_blockheads_tools_lib::game::{chunk::Chunk, coord::ChunkCoord};
use wgpu::util::DeviceExt;
use zune_png::PngDecoder;

const ID_TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;

pub(crate) enum ResizeOutcome {
    Unchanged,
    Resized,
}

pub(crate) struct GeometryBuffer {
    size: (u32, u32),
    mesh_uv: Texture,
    mesh_normal: Texture,
    mesh_translucency: Texture,
    voxel_uv: Texture,
    voxel_normal: Texture,
    voxel_translucency: Texture,
    voxel_translucent_depth: Texture,
    // Per-pixel flags (hovered/selected/mesh_opaque/voxel_opaque) are packed
    // into the .w channel of voxel_normal to stay within the 4 color
    // attachment limit guaranteed by WebGPU.
    ssao_raw: Texture,
    ssao_blur: Texture,
    // transparent voxels needs depth texture of meshes to be obscured correctly during ray marching
    mesh_depth: Texture,
    // Depth values are also written to regular color targets because
    // sampling Depth32Float textures is broken on wgpu's GL backend
    // (WebGL fallback): textureLoad via DepthOnly views returns 0.
    mesh_depth_color: Texture,
    // .r = first translucent depth, .g = opaque voxel depth (was R16Float;
    // widened to Rg16Float so the voxel pass stays within 4 color targets)
    dyn_obj_id: Texture,
    overlay: Texture,
}

impl GeometryBuffer {
    pub const DEFAULT_WIDTH: u32 = 1920;
    pub const DEFAULT_HEIGHT: u32 = 1080;

    pub fn new(size: (u32, u32), device: &wgpu::Device) -> Self {
        let mesh_uv = Texture::new(
            size,
            device,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            wgpu::TextureFormat::Rg16Float,
        );
        let mesh_normal = Texture::new(
            size,
            device,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            wgpu::TextureFormat::Rgba16Float,
        );
        let mesh_translucency = Texture::new(
            size,
            device,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            wgpu::TextureFormat::Bgra8Unorm,
        );
        let voxel_uv = Texture::new(
            size,
            device,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            wgpu::TextureFormat::Rg16Float,
        );
        let voxel_normal = Texture::new(
            size,
            device,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            wgpu::TextureFormat::Rgba16Float,
        );
        let voxel_translucency = Texture::new(
            size,
            device,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            wgpu::TextureFormat::Bgra8Unorm,
        );
        let voxel_translucent_depth = Texture::new(
            size,
            device,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            wgpu::TextureFormat::Rg16Float,
        );
        let downscale = 2;
        let ssao_raw_texture = Texture::new(
            (size.0 / downscale, size.1 / downscale),
            device,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            wgpu::TextureFormat::R8Unorm,
        );
        let ssao_blur_texture = Texture::new(
            (size.0 / downscale, size.1 / downscale),
            device,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            wgpu::TextureFormat::R8Unorm,
        );
        let depth_texture = Texture::new(
            size,
            device,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            wgpu::TextureFormat::Depth32Float,
        );
        let mesh_depth_color = Texture::new(
            size,
            device,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            wgpu::TextureFormat::R32Float,
        );
        let dyn_obj_id_texture = Texture::new(
            size,
            device,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            ID_TEXTURE_FORMAT,
        );
        Self {
            size,
            mesh_uv,
            mesh_normal,
            mesh_translucency,
            voxel_uv,
            voxel_normal,
            voxel_translucency,
            voxel_translucent_depth,
            ssao_raw: ssao_raw_texture,
            ssao_blur: ssao_blur_texture,
            mesh_depth: depth_texture,
            mesh_depth_color,
            dyn_obj_id: dyn_obj_id_texture,
            overlay: Texture::new(
                size,
                device,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                wgpu::TextureFormat::Bgra8Unorm,
            ),
        }
    }

    pub fn default(device: &wgpu::Device) -> Self {
        Self::new((Self::DEFAULT_WIDTH, Self::DEFAULT_HEIGHT), device)
    }

    pub fn resize(&mut self, size: (u32, u32), device: &wgpu::Device) -> ResizeOutcome {
        if self.size != size {
            *self = Self::new(size, device);
            ResizeOutcome::Resized
        } else {
            ResizeOutcome::Unchanged
        }
    }
}

mod composite;
mod grid;
mod item;
pub(crate) mod item_grid;
mod mesh;
mod ssao;
pub(crate) mod voxel;

pub struct RenderResources {
    camera_buf: wgpu::Buffer,
    hover_on_block_buf: wgpu::Buffer,
    selected_block_buf: wgpu::Buffer,
    hover_on_id_buf: wgpu::Buffer,
    selected_id_buf: wgpu::Buffer,

    g_buffer: GeometryBuffer,

    // Stores the object ID of the pixel under cursor from g_buffer.dyn_obj_id
    staging_buffer: wgpu::Buffer,
    hover_on_dyn_obj_id: Arc<Mutex<Option<(DwChunkObjId, ChunkCoord)>>>,
    is_mapping: Arc<AtomicBool>,
    has_new_copy: Arc<AtomicBool>,

    voxel: voxel::VoxelRenderer,
    voxel_tex: Texture,
    dw_item: item::DwItemRenderer,
    dw_mesh: mesh::DwMeshRenderer,
    grid: grid::GridRenderer,
    composite: composite::CompositeRenderer,
    ssao: ssao::SsaoRenderer,
    ssao_blur: ssao::SsaoBlurRenderer,
    item_grid: item_grid::ItemGridRenderer,

    render_settings_buf: wgpu::Buffer,

    albedo_texture: Texture,
    items_texture: Texture,
    reflect_texture: Texture,
    destruct_texture: Texture,
    hd_textures: bool,
    target_format: wgpu::TextureFormat,
}

impl RenderResources {
    const STAGING_BUFFER_SIZE: u64 = std::mem::size_of::<(u32, u32)>() as u64; // read raw_id and packed_chunk

    fn load_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        base_name: &str,
        base_size: (u32, u32),
        hd: bool,
    ) -> Texture {
        let bytes: &'static [u8] = match (base_name, hd) {
            ("TileMap", true) => include_bytes!("../resources/TileMap_HD.png"),
            ("TileMap", false) => include_bytes!("../resources/TileMap.png"),
            ("Items", true) => include_bytes!("../resources/Items_HD.png"),
            ("Items", false) => include_bytes!("../resources/Items.png"),
            ("TileReflect", true) => include_bytes!("../resources/TileReflect_HD.png"),
            ("TileReflect", false) => include_bytes!("../resources/TileReflect.png"),
            ("TileDestruct", true) => include_bytes!("../resources/TileDestruct_HD.png"),
            ("TileDestruct", false) => include_bytes!("../resources/TileDestruct.png"),
            _ => unreachable!(),
        };
        let size = if hd {
            (base_size.0 * 4, base_size.1 * 4)
        } else {
            base_size
        };
        let mut decoder = PngDecoder::new(bytes);
        let img = decoder.decode().unwrap().u8().unwrap();
        Texture::from_img(img.as_slice(), size, device, queue)
    }

    pub fn new(
        state: &egui_wgpu::RenderState,
        camera_buf: wgpu::Buffer,
        selected_block_buf: wgpu::Buffer,
        hover_on_block_buf: wgpu::Buffer,
        hover_on_dyn_obj_id: Arc<Mutex<Option<(DwChunkObjId, ChunkCoord)>>>,
        hd_textures: bool,
    ) -> Self {
        let device = &state.device;
        let queue = &state.queue;
        let target_format = state.target_format;

        let albedo_texture = Self::load_texture(device, queue, "TileMap", (512, 512), hd_textures);
        let items_texture = Self::load_texture(device, queue, "Items", (512, 256), hd_textures);
        let reflect_texture =
            Self::load_texture(device, queue, "TileReflect", (512, 512), hd_textures);
        let destruct_texture =
            Self::load_texture(device, queue, "TileDestruct", (512, 512), hd_textures);
        let g_buffer = GeometryBuffer::default(device);
        let staging_buffer = device.create_buffer(&wgpu::wgt::BufferDescriptor {
            label: Some("staging buffer"),
            size: Self::STAGING_BUFFER_SIZE,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let render_settings_buf = RenderSettings::default().buffer(device);
        let composite = composite::CompositeRenderer::new(
            device,
            &g_buffer,
            target_format,
            &render_settings_buf,
            &camera_buf,
            &albedo_texture,
            &reflect_texture,
            &destruct_texture,
        );
        let (hover_on_id_buf, selected_id_buf) = {
            let id_uniform = DwChunkObjIdUniform::default();
            (
                id_uniform.create_buffer(device),
                id_uniform.create_buffer(device),
            )
        };
        let default_world_dim_x =
            voxel::VoxelRenderer::DEFAULT_WORLD_WIDTH_CHUNK * Chunk::NUM_BLOCK_PER_ROW as u32;
        // Padded to 16 bytes: WebGL requires uniform binding sizes to be
        // multiples of 16 (BUFFER_BINDINGS_NOT_16_BYTE_ALIGNED is unsupported).
        let world_dim_x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("World Dim X Buffer"),
            contents: bytemuck::cast_slice(&[default_world_dim_x, 0, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let voxel_tex = voxel_util::create_texture(
            device,
            queue,
            voxel::VoxelRenderer::DEFAULT_WORLD_WIDTH_CHUNK as usize,
        );

        Self {
            voxel: voxel::VoxelRenderer::new(
                device,
                queue,
                &camera_buf,
                world_dim_x_buf.clone(),
                &voxel_tex,
                &selected_block_buf,
                &hover_on_block_buf,
                &hover_on_id_buf,
                &selected_id_buf,
                &g_buffer,
                &render_settings_buf,
                &albedo_texture,
                &reflect_texture,
                &destruct_texture,
            ),
            voxel_tex,
            dw_item: item::DwItemRenderer::new(
                device,
                &camera_buf,
                &items_texture,
                &albedo_texture,
                &hover_on_id_buf,
                &selected_id_buf,
                &render_settings_buf,
                &world_dim_x_buf,
                &destruct_texture,
                &reflect_texture,
            ),
            dw_mesh: mesh::DwMeshRenderer::new(
                device,
                &camera_buf,
                &albedo_texture,
                &render_settings_buf,
                &world_dim_x_buf,
                &hover_on_id_buf,
                &selected_id_buf,
            ),
            grid: grid::GridRenderer::new(
                device,
                &camera_buf,
                &world_dim_x_buf,
                &render_settings_buf,
                target_format,
            ),
            ssao: ssao::SsaoRenderer::new(device, queue, &camera_buf, &g_buffer),
            ssao_blur: ssao::SsaoBlurRenderer::new(device, &g_buffer, &camera_buf),
            composite,
            item_grid: item_grid::ItemGridRenderer::new(
                device,
                &items_texture,
                &albedo_texture,
                target_format,
                &render_settings_buf,
                &camera_buf,
                &destruct_texture,
                &reflect_texture,
            ),

            camera_buf,
            selected_block_buf,
            hover_on_block_buf,
            hover_on_id_buf,
            selected_id_buf,

            g_buffer,

            staging_buffer,
            hover_on_dyn_obj_id,
            is_mapping: Arc::new(AtomicBool::new(false)),
            has_new_copy: Arc::new(AtomicBool::new(false)),
            render_settings_buf,
            albedo_texture,
            items_texture,
            reflect_texture,
            destruct_texture,
            hd_textures,
            target_format,
        }
    }

    pub fn voxel_tex(&self) -> &Texture {
        &self.voxel_tex
    }

    pub fn replace_voxel_tex(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        new_voxel_tex: Texture,
        world_dim_x: u32,
    ) {
        self.voxel_tex = new_voxel_tex;
        self.voxel
            .replace_voxel_tex(device, queue, &self.voxel_tex, world_dim_x);
    }

    pub fn resize(&mut self, size: (u32, u32), device: &wgpu::Device) {
        if let ResizeOutcome::Resized = self.g_buffer.resize(size, device) {
            self.composite.resize(&self.g_buffer, device);
            self.ssao.resize(&self.camera_buf, &self.g_buffer, device);
            self.ssao_blur
                .resize(&self.g_buffer, &self.camera_buf, device);
            self.voxel.resize(&self.g_buffer, device);
        }
    }

    pub fn recreate_with_hd_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hd: bool,
    ) {
        if self.hd_textures == hd {
            return;
        }

        self.hd_textures = hd;

        // Reload textures with new HD setting
        self.albedo_texture = Self::load_texture(device, queue, "TileMap", (512, 512), hd);
        self.items_texture = Self::load_texture(device, queue, "Items", (512, 256), hd);
        self.reflect_texture = Self::load_texture(device, queue, "TileReflect", (512, 512), hd);
        self.destruct_texture = Self::load_texture(device, queue, "TileDestruct", (512, 512), hd);

        // Recreate renderers that depend on these textures, preserving world state.
        let world_dim_x_buf = self.voxel.world_dim_x_buf.clone();

        // Recreate voxel renderer
        self.voxel = voxel::VoxelRenderer::new(
            device,
            queue,
            &self.camera_buf,
            world_dim_x_buf.clone(),
            &self.voxel_tex,
            &self.selected_block_buf,
            &self.hover_on_block_buf,
            &self.hover_on_id_buf,
            &self.selected_id_buf,
            &self.g_buffer,
            &self.render_settings_buf,
            &self.albedo_texture,
            &self.reflect_texture,
            &self.destruct_texture,
        );

        // Recreate item renderer
        self.dw_item = item::DwItemRenderer::new(
            device,
            &self.camera_buf,
            &self.items_texture,
            &self.albedo_texture,
            &self.hover_on_id_buf,
            &self.selected_id_buf,
            &self.render_settings_buf,
            &world_dim_x_buf,
            &self.destruct_texture,
            &self.reflect_texture,
        );

        // Recreate mesh renderer
        self.dw_mesh = mesh::DwMeshRenderer::new(
            device,
            &self.camera_buf,
            &self.albedo_texture,
            &self.render_settings_buf,
            &world_dim_x_buf,
            &self.hover_on_id_buf,
            &self.selected_id_buf,
        );

        // Recreate composite renderer
        self.composite = composite::CompositeRenderer::new(
            device,
            &self.g_buffer,
            self.target_format,
            &self.render_settings_buf,
            &self.camera_buf,
            &self.albedo_texture,
            &self.reflect_texture,
            &self.destruct_texture,
        );

        // Recreate item grid renderer
        self.item_grid = item_grid::ItemGridRenderer::new(
            device,
            &self.items_texture,
            &self.albedo_texture,
            self.target_format,
            &self.render_settings_buf,
            &self.camera_buf,
            &self.destruct_texture,
            &self.reflect_texture,
        );
    }

    pub fn render_mesh_pass(&self, render_pass: &mut wgpu::RenderPass<'_>, dw_buf: &[DwChunkBuf]) {
        self.dw_mesh.render(render_pass, dw_buf);
    }

    pub fn render_mesh_translucency_pass(
        &self,
        render_pass: &mut wgpu::RenderPass<'_>,
        dw_buf: &[DwChunkBuf],
    ) {
        self.dw_mesh.render_translucency(render_pass, dw_buf);
    }

    pub fn render_voxel_pass(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        self.voxel.render(render_pass);
    }

    pub fn render_annotation_pass(
        &self,
        render_pass: &mut wgpu::RenderPass<'_>,
        dw_buf: &[DwChunkBuf],
        render_settings: &RenderSettings,
        blockhead_instances: &Option<(wgpu::Buffer, u32)>,
    ) {
        if render_settings.render_dw_item {
            self.dw_item
                .render(render_pass, dw_buf, blockhead_instances);
        }
        if render_settings.show_grid {
            self.grid.render(render_pass);
        }
    }

    pub fn render_annotation_id_pass(
        &self,
        render_pass: &mut wgpu::RenderPass<'_>,
        dw_buf: &[DwChunkBuf],
        render_settings: &RenderSettings,
        blockhead_instances: &Option<(wgpu::Buffer, u32)>,
    ) {
        if render_settings.render_dw_item {
            self.dw_item
                .render_id(render_pass, dw_buf, blockhead_instances);
        }
    }

    pub fn composite(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        self.composite.render(render_pass);
    }

    pub fn copy_hover_id(&self, pos: (u32, u32), encoder: &mut wgpu::CommandEncoder) {
        // Don't copy if the buffer is being mapped; or if the previous copy has not been consumed yet
        if self.is_mapping.load(Ordering::SeqCst) || self.has_new_copy.load(Ordering::SeqCst) {
            return;
        }

        let (x, y) = pos;
        let (sx, sy) = self.g_buffer.size;
        if x < sx && y < sy {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfoBase {
                    texture: &self.g_buffer.dyn_obj_id.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfoBase {
                    buffer: &self.staging_buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: None,
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            self.has_new_copy.store(true, Ordering::SeqCst);
        }
    }

    pub fn try_read_id(&self) {
        // Don't map when there's no new copy; or if there's an ongoing mapping
        if !self.has_new_copy.load(Ordering::SeqCst) || self.is_mapping.load(Ordering::SeqCst) {
            return;
        }

        self.is_mapping.store(true, Ordering::SeqCst);
        self.has_new_copy.store(false, Ordering::SeqCst);
        let is_mapping = self.is_mapping.clone();
        let hover_on_dyn_obj_id = self.hover_on_dyn_obj_id.clone();
        let staging_buffer = self.staging_buffer.clone();

        let bounds = 0..RenderResources::STAGING_BUFFER_SIZE;
        self.staging_buffer
            .map_async(wgpu::MapMode::Read, bounds.clone(), move |result| {
                if result.is_ok() {
                    let u32_size = std::mem::size_of::<u32>();
                    let buffer_view = staging_buffer.get_mapped_range(bounds);
                    let raw_id = u32::from_ne_bytes(
                        buffer_view[0..u32_size]
                            .try_into()
                            .expect("array size should be exactly 4"),
                    );
                    let packed_chunk = u32::from_ne_bytes(
                        buffer_view[u32_size..u32_size + u32_size]
                            .try_into()
                            .expect("array size should be exactly 4"),
                    );
                    let chunk_y = packed_chunk & 0b11111;
                    let chunk_x = packed_chunk >> 5;
                    let mut guard = hover_on_dyn_obj_id.lock().expect("should lock mutex");
                    *guard = DwChunkObjId::try_from_u32(raw_id)
                        .map(|id| (id, ChunkCoord::new(chunk_x, chunk_y as u8).unwrap()));
                }
                staging_buffer.unmap();
                is_mapping.store(false, Ordering::SeqCst);
            });
    }
}

pub struct Render3dCallback {
    pub camera_uniform: CameraUniform,
    pub dw_chunks: Vec<DwChunkBuf>,
    pub blockhead_instances: Option<(wgpu::Buffer, u32)>,
    pub selected_block_coord_uniform: GpuCoordUniform,
    pub hover_on_block_coord_uniform: GpuCoordUniform,
    pub hover_on_id_uniform: DwChunkObjIdUniform,
    pub selected_id_uniform: DwChunkObjIdUniform,
    pub mouse_physical_pos: Option<(f32, f32)>,
    pub world_viewport_rect: egui::Rect,
    pub render_settings: RenderSettings,
}

impl egui_wgpu::CallbackTrait for Render3dCallback {
    fn prepare(
        &self,
        device: &eframe::wgpu::Device,
        queue: &eframe::wgpu::Queue,
        screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut eframe::wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<eframe::wgpu::CommandBuffer> {
        let r: &mut RenderResources = callback_resources.get_mut().unwrap();
        let (vp_w, vp_h) = (self.world_viewport_rect.size() * screen_descriptor.pixels_per_point)
            .round()
            .into();
        r.resize((vp_w as u32, vp_h as u32), device);
        queue.write_buffer(
            &r.camera_buf,
            0,
            bytemuck::cast_slice(&[self.camera_uniform]),
        );
        queue.write_buffer(
            &r.selected_block_buf,
            0,
            bytemuck::cast_slice(&[self.selected_block_coord_uniform]),
        );
        queue.write_buffer(
            &r.hover_on_block_buf,
            0,
            bytemuck::cast_slice(&[self.hover_on_block_coord_uniform]),
        );
        queue.write_buffer(
            &r.hover_on_id_buf,
            0,
            bytemuck::cast_slice(&[self.hover_on_id_uniform]),
        );
        queue.write_buffer(
            &r.selected_id_buf,
            0,
            bytemuck::cast_slice(&[self.selected_id_uniform]),
        );
        queue.write_buffer(
            &r.render_settings_buf,
            0,
            bytemuck::cast_slice(&[self.render_settings.uniform()]),
        );
        {
            let mut render_pass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mesh pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &r.g_buffer.mesh_uv.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &r.g_buffer.mesh_normal.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &r.g_buffer.dyn_obj_id.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &r.g_buffer.mesh_depth_color.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            // Depth 1.0 = far; must not clear to 0
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &r.g_buffer.mesh_depth.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if self.render_settings.render_dw_mesh {
                r.render_mesh_pass(&mut render_pass, &self.dw_chunks);
            }
        }

        {
            // Translucent mesh color. Split into its own pass because WebGL
            // cannot mix blended and non-blended color targets in one pipeline.
            let mut render_pass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mesh translucency pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &r.g_buffer.mesh_translucency.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &r.g_buffer.mesh_depth.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if self.render_settings.render_dw_mesh {
                r.render_mesh_translucency_pass(&mut render_pass, &self.dw_chunks);
            }
        }

        {
            let mut render_pass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mesh translucent depth pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &r.g_buffer.mesh_depth_color.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &r.g_buffer.mesh_depth.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if self.render_settings.render_dw_mesh {
                r.dw_mesh
                    .render_translucent_depth(&mut render_pass, &self.dw_chunks);
            }
        }

        {
            let mut render_pass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voxel pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &r.g_buffer.voxel_uv.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &r.g_buffer.voxel_normal.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &r.g_buffer.voxel_translucency.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &r.g_buffer.voxel_translucent_depth.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            r.render_voxel_pass(&mut render_pass);
        }

        if self.render_settings.enable_ssao {
            {
                let mut render_pass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ssao pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &r.g_buffer.ssao_raw.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                r.ssao.render(&mut render_pass);
            }

            {
                let mut render_pass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ssao blur pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &r.g_buffer.ssao_blur.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                r.ssao_blur.render(&mut render_pass);
            }
        }

        {
            // Annotation color pass. Split from the id pass because WebGL
            // cannot mix blended and non-blended color targets in one pipeline.
            let mut render_pass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("annotation color pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &r.g_buffer.overlay.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            r.render_annotation_pass(
                &mut render_pass,
                &self.dw_chunks,
                &self.render_settings,
                &self.blockhead_instances,
            );
        }

        if self.render_settings.render_dw_item {
            let mut render_pass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("annotation id pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &r.g_buffer.dyn_obj_id.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            r.render_annotation_id_pass(
                &mut render_pass,
                &self.dw_chunks,
                &self.render_settings,
                &self.blockhead_instances,
            );
        }

        if let Some((x, y)) = self.mouse_physical_pos {
            let x = x.round() as u32;
            let y = y.round() as u32;
            r.copy_hover_id((x, y), egui_encoder);
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut eframe::wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let r: &RenderResources = callback_resources.get().unwrap();
        r.composite(render_pass);
    }
}

pub enum ItemGridInstances {
    Items,
    Custom {
        instances: Vec<DwItemInstanceRaw>, // we are doing malloc per frame :(
    },
}

pub struct ItemGridCallback {
    pub hovered_index: Option<u32>,
    pub selected_index: Option<u32>,
    /// Viewport in grid-pixel space: origin = scroll offset, size = visible area.
    pub viewport: egui::Rect,
    pub pixels_per_point: f32,
    pub id: egui::Id,
    pub instances: ItemGridInstances,
}

impl egui_wgpu::CallbackTrait for ItemGridCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let r: &mut RenderResources = callback_resources.get_mut().unwrap();
        r.item_grid.prepare(
            device,
            queue,
            self.hovered_index,
            self.selected_index,
            self.viewport,
            self.pixels_per_point,
            self.id,
            &self.instances,
        );
        Vec::new()
    }
    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let r: &RenderResources = callback_resources.get().unwrap();
        r.item_grid.render(render_pass, &self.id, &self.instances);
    }
}
