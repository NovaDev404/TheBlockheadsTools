//!include camera_uniform.wgsl

//!include id_uniform.wgsl

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var tilemap_texture: texture_2d<f32>;
@group(0) @binding(2) var tilemap_sampler: sampler;

struct VertexInput {
    @location(0) @interpolate(flat) id: u32,
    @location(1) @interpolate(flat) chunk: u32,
    @location(2) position: vec3<f32>,
    @location(3) normal: vec3<f32>,
    @location(4) tex_coords: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) tex_coords: vec2<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) id: u32,
    @location(3) @interpolate(flat) chunk: u32,
    @location(4) world_pos: vec3<f32>,
};

//!include render_settings.wgsl

@group(0) @binding(3) var<uniform> render_settings: RenderSettings;
@group(0) @binding(4) var<uniform> world_dim_x: vec4<u32>; // .x = world dim (padded to 16 bytes for WebGL)
@group(0) @binding(5) var<uniform> hover_on_id: IdUniform;
@group(0) @binding(6) var<uniform> selected_id: IdUniform;

struct FragmentOutput {
    @location(0) uv: vec2<f32>,
    // .w packs the per-pixel flags bitmask (hovered/selected/mesh_opaque)
    @location(1) normal: vec4<f32>,
    @location(2) id: vec2<u32>,
    // Frag depth duplicated into a color target: sampling Depth32Float
    // textures returns 0 on wgpu's GL backend (WebGL fallback).
    @location(3) depth_color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@vertex
fn vs_main(model: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    var pos_in_view = model.position - camera.world_offset.xyz;
    if (render_settings.enable_cyclic == 1u) {
        let world_width = f32(world_dim_x.x);
        pos_in_view.x -= world_width * round(pos_in_view.x / world_width);
    }
    out.clip_position = camera.view_proj * vec4<f32>(pos_in_view, 1.0);
    out.tex_coords = model.tex_coords;
    out.id = model.id;
    out.chunk = model.chunk;
    out.normal = model.normal;
    out.world_pos = vec3<f32>(camera.world_offset.x + pos_in_view.x, model.position.y, model.position.z);
    return out;
}

fn calculate_translucent_lighting(base_color: vec3<f32>, face_normal: vec3<f32>, view_dir: vec3<f32>) -> vec3<f32> {
    let light_direction = normalize(render_settings.light_dir);
    let ambient_light = render_settings.ambient_light;
    let diffuse_factor = max(dot(face_normal, light_direction), 0.0);
    let final_light_factor = ambient_light + (1.0 - ambient_light) * diffuse_factor;

    // Specular is ignored for meshes for now
    return base_color * final_light_factor;
}

@fragment
fn fs_main(in: VertexOutput) -> FragmentOutput {
    let color = textureSample(tilemap_texture, tilemap_sampler, in.tex_coords);

    if (color.a == 0.0) {
        discard;
    }

    var output: FragmentOutput;
    output.id = vec2<u32>(in.id, in.chunk);

    var mesh_flags = 0u;
    if (in.id != 0u || in.chunk != 0u) {
        let hovered = hover_on_id.is_some != 0u
            && in.chunk == hover_on_id.chunk
            && in.id == hover_on_id.id;

        if (hovered) {
            mesh_flags |= 1u;
        }

        let selected = selected_id.is_some != 0u
            && in.chunk == selected_id.chunk
            && in.id == selected_id.id;

        if (selected) {
            mesh_flags |= 2u;
        }
    }

    if (color.a < 1.0) {
        // Translucent mesh pixel: gbuffer targets are cleared; the color is
        // written by the separate fs_translucent pass.
        output.uv = vec2<f32>(0.0);
        output.normal = vec4<f32>(0.0, 0.0, 1.0, f32(mesh_flags));
        output.depth = 1.0; // Don't write to depth
    } else {
        // Opaque mesh pixel
        output.depth = in.clip_position.z;
        output.uv = in.tex_coords;
        // Bit 2 is mesh_opaque
        output.normal = vec4<f32>(in.normal, f32(mesh_flags | (1u << 2u)));
    }
    output.depth_color = vec4<f32>(output.depth);

    return output;
}

struct TranslucentOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

// Single-target translucent pass. Split from fs_main because WebGL cannot
// mix blended and non-blended color targets in one pipeline (INDEPENDENT_BLEND).
@fragment
fn fs_translucent(in: VertexOutput) -> TranslucentOutput {
    let color = textureSample(tilemap_texture, tilemap_sampler, in.tex_coords);

    // Only translucent pixels; opaque pixels already wrote to the gbuffer pass
    if (color.a >= 1.0 || color.a == 0.0) {
        discard;
    }

    let view_dir = normalize(camera.camera_pos.xyz - (in.world_pos - camera.world_offset.xyz));
    let lit_rgb = calculate_translucent_lighting(color.rgb, normalize(in.normal), view_dir);

    var output: TranslucentOutput;
    output.color = vec4<f32>(lit_rgb, color.a);
    output.depth = 1.0; // Same as fs_main: don't write to depth
    return output;
}

struct TranslucentDepthOutput {
    @location(0) depth_color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fs_translucent_depth(in: VertexOutput) -> TranslucentDepthOutput {
    let color = textureSample(tilemap_texture, tilemap_sampler, in.tex_coords);

    // Discard fully opaque pixels (they already wrote depth in main pass)
    // Discard fully transparent pixels (they shouldn't write depth)
    if (color.a >= 1.0 || color.a == 0.0) {
        discard;
    }

    // Write actual depth for translucent pixels
    var output: TranslucentDepthOutput;
    output.depth_color = vec4<f32>(in.clip_position.z);
    output.depth = in.clip_position.z;
    return output;
}
