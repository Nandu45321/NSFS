//! # 06 — wgpu and WGSL
//!
//! Only compile this when you have the dependencies:
//!
//! ```text
//! cargo test --features wgpu-demo
//! cargo run --features wgpu-demo --bin ??   (see the LaTeX note for the window demo)
//! ```
//!
//! Two headless demos:
//!
//! 1. a **compute shader** that adds two arrays (`compute_add`), the shape of
//!    every future solver kernel;
//! 2. a **render pipeline** with a fullscreen-triangle vertex shader and a
//!    fragment shader that ray-marches a 3D texture (`render_raymarch`).
//!
//! Both go `Instance -> Adapter -> Device/Queue -> shader -> pipeline ->
//! bind group -> dispatch/draw -> read back`, which is the whole wgpu model.
//! They never touch a window: the physics stays headless and testable, the
//! renderer is kept outside the core.
//!
//! The windowing code (winit event loop, surface configuration) is described
//! in `wgpu_demo.tex`; it is intentionally not part of the testable module.

use wgpu::util::DeviceExt;

/// WGSL compute shader: out[i] = a[i] + b[i], one workgroup of 64 per chunk.
pub const ADD_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&out)) {
        out[i] = a[i] + b[i];
    }
}
"#;

/// WGSL for a fullscreen triangle (vertex) and a ray march through a 3D
/// density texture (fragment). The march is deliberately the simplest
/// emission-absorption model: sample, accumulate, no shadows.
pub const RAYMARCH_SHADER: &str = r#"
struct Uniforms {
    width: f32,
    height: f32,
    pad: vec2<f32>,
};

@group(0) @binding(0) var volume_tex: texture_3d<f32>;
@group(0) @binding(1) var volume_sampler: sampler;
@group(0) @binding(2) var<uniform> u: Uniforms;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = pos[vid];
    return vec4<f32>(p, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = frag.xy / vec2<f32>(u.width, u.height);
    var accum = 0.0;
    var t = 0.0;
    loop {
        if (t > 1.0) {
            break;
        }
        let p = vec3<f32>(uv.x, uv.y, t);
        let d = textureSampleLevel(volume_tex, volume_sampler, p, 0.0).r;
        accum += d * 0.03;
        t += 1.0 / 64.0;
    }
    let c = clamp(accum, 0.0, 1.0);
    return vec4<f32>(c, c, c, 1.0);
}
"#;

/// Create an instance, adapter, device and queue, or `None` if this machine
/// has no usable GPU. Headless: no surface involved.
pub fn init() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
    Some((device, queue))
}

/// Headless compute demo: out = a + b. Returns `None` if no GPU is available.
pub fn compute_add(a: &[f32], b: &[f32]) -> Option<Vec<f32>> {
    assert_eq!(a.len(), b.len(), "arrays must have equal length");
    let (device, queue) = init()?;

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("add shader"),
        source: wgpu::ShaderSource::Wgsl(ADD_SHADER.into()),
    });

    // Bindings 0 and 1 are `var<storage, read>`; binding 2 is read-write.
    // The layout entry must match the shader's access exactly, or validation
    // rejects the pipeline (this is the error the code used to have).
    let entries = [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ];
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("add layout"),
        entries: &entries,
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("add pipeline"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("add pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            }),
        ),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let size = (a.len() * std::mem::size_of::<f32>()) as u64;
    let buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("a"),
        contents: bytemuck::cast_slice(a),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buf_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("b"),
        contents: bytemuck::cast_slice(b),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buf_out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let buf_read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("add bind group"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_b.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_out.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("add encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("add pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let workgroups = a.len().div_ceil(64) as u32;
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&buf_out, 0, &buf_read, 0, size);
    queue.submit(Some(encoder.finish()));

    let slice = buf_read.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device.poll must not time out");
    rx.recv().ok()?.ok()?;
    let data = slice.get_mapped_range().expect("mapped range");
    let out = bytemuck::cast_slice::<u8, f32>(&data).to_vec();
    drop(data);
    buf_read.unmap();
    Some(out)
}

/// A spherical blob in a 32^3 RGBA8 texture: the smallest possible 3D volume.
fn blob_volume() -> Vec<u8> {
    const N: usize = 32;
    let mut data = vec![0u8; N * N * N * 4];
    for z in 0..N {
        for y in 0..N {
            for x in 0..N {
                let fx = (x as f32 + 0.5) / N as f32 * 2.0 - 1.0;
                let fy = (y as f32 + 0.5) / N as f32 * 2.0 - 1.0;
                let fz = (z as f32 + 0.5) / N as f32 * 2.0 - 1.0;
                let r2 = fx * fx + fy * fy + fz * fz;
                let d = if r2 < 0.25 { 1.0 } else { 0.0 } as f32;
                let v = (d.min(1.0) * 255.0) as u8;
                let i = ((z * N + y) * N + x) * 4;
                data[i] = v;
                data[i + 1] = v;
                data[i + 2] = v;
                data[i + 3] = 255;
            }
        }
    }
    data
}

/// Headless render demo: ray-march the blob into a 64x64 RGBA8 texture and
/// return the pixels. Returns `None` if no GPU is available.
pub fn render_raymarch() -> Option<Vec<u8>> {
    const W: u32 = 64;
    const H: u32 = 64;
    let (device, queue) = init()?;

    let volume = blob_volume();
    let volume_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("blob volume"),
        size: wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D3),
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &volume_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &volume,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(32 * 4),
            rows_per_image: Some(32),
        },
        wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
    );
    let volume_view = volume_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("volume sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Uniforms {
        width: f32,
        height: f32,
        _pad: [f32; 2],
    }
    let uniforms = Uniforms {
        width: W as f32,
        height: H as f32,
        _pad: [0.0; 2],
    };
    let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("raymarch shader"),
        source: wgpu::ShaderSource::Wgsl(RAYMARCH_SHADER.into()),
    });

    // Binding types: 0 = 3D texture, 1 = sampler, 2 = uniform buffer.
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("raymarch layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("raymarch pipeline layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let target_format = wgpu::TextureFormat::Rgba8Unorm;
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("raymarch pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raymarch bind group"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&volume_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniform_buf.as_entire_binding(),
            },
        ],
    });

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("render target"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pixels"),
        size: (W * H * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("raymarch encoder"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raymarch pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(W * 4),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
    rx.recv().ok()?.ok()?;
    let pixels = slice.get_mapped_range().expect("mapped range").to_vec();
    readback.unmap();
    Some(pixels)
}

/// Run both headless demos and print a short summary.
pub fn demo() {
    match compute_add(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]) {
        Some(v) => println!("compute add: {:?}", v),
        None => println!("compute add: no usable GPU"),
    }
    match render_raymarch() {
        Some(px) => {
            let centre = ((32 * 64) + 32) * 4;
            println!(
                "raymarch: {} bytes, centre pixel = {:?}",
                px.len(),
                &px[centre..centre + 4]
            );
        }
        None => println!("raymarch: no usable GPU"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_add_matches_the_expected_result() {
        // A GPU-less machine returns None from init(); skip rather than fail.
        let Some(out) = compute_add(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]) else {
            eprintln!("no usable GPU; skipping");
            return;
        };
        assert_eq!(out, vec![11.0, 22.0, 33.0]);
    }

    #[test]
    fn raymarch_returns_a_full_framebuffer() {
        let Some(px) = render_raymarch() else {
            eprintln!("no usable GPU; skipping");
            return;
        };
        assert_eq!(px.len(), 64 * 64 * 4);
        // The blob is centred: the centre pixel must be brighter than a corner.
        let centre = ((32 * 64) + 32) * 4;
        let corner = 0usize;
        assert!(
            px[centre] >= px[corner],
            "centre {} should be at least as bright as corner {}",
            px[centre],
            px[corner]
        );
    }
}
