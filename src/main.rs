use winit::{event::*, event_loop::EventLoop, window::WindowBuilder};
use std::sync::Arc;
use wgpu::util::DeviceExt;
use std::collections::HashSet;
use winit::keyboard::KeyCode;
use std::time::Instant;
mod octree;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    position: [f32; 4], // Usamos 4 para alinhar (x, y, z, padding)
    direction: [f32; 4], // Direção da câmera (pode ser usada para olhar em direções diferentes)
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct GridUniform {
    size_x: u32,
    size_y: u32,
    size_z: u32,
    _padding: u32, // Padding para alinhamento
}

const GRID_SIZE_X: u32 = 512*8/8;
const GRID_SIZE_Y: u32 = 162;
const GRID_SIZE_Z: u32 = 512*8/8;

async fn run() {

    let mut keys_pressed = HashSet::new();
    let mut last_frame_time = Instant::now();
    let mut is_fullscreen = false;

    let mut camera_struct = CameraUniform { position: [GRID_SIZE_X as f32 / 2.0, GRID_SIZE_Y as f32 + 2.0*8.0, GRID_SIZE_Z as f32 / 2.0, 1.0], direction: [0.0, 0.0, 1.0, 0.0] };

    let mut yaw: f32 = 0.8;
    let mut pitch: f32 = 0.0;

    let event_loop = EventLoop::new().unwrap();
    let window = Arc::new(WindowBuilder::new().build(&event_loop).unwrap());
    let size = window.inner_size();
    window.set_cursor_grab(winit::window::CursorGrabMode::Confined).ok();
    window.set_cursor_visible(false);

    let instance = wgpu::Instance::default();
    let surface = instance.create_surface(window.clone()).unwrap();
    let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions::default()).await.unwrap();
    let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor::default(), None).await.unwrap();

    let mut config = surface.get_default_config(&adapter, size.width, size.height).unwrap();
    surface.configure(&device, &config);

    // --- RECURSOS DE TEXTURA ---
    let texture_extent = wgpu::Extent3d {
        width: 800,
        height: 600,
        depth_or_array_layers: 1,
    };
    let raytrace_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Raytrace Texture"),
        size: texture_extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let raytrace_view = raytrace_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    // --- DADOS DA CENA ---

    // Carregar a imagem de Perlin noise
    let perlin_img = image::open("assets/perlin_noise.png")
        .expect("Failed to load perlin_noise.png")
        .to_luma8();
    let (img_width, img_height) = perlin_img.dimensions();
    println!("Loaded Perlin noise image: {}x{}", img_width, img_height);

    // Criar um mapa baseado na imagem de Perlin noise
    let mut grid_data = vec![0u8; (GRID_SIZE_X * GRID_SIZE_Y * GRID_SIZE_Z) as usize];

    for z in 0..GRID_SIZE_Z {
        for x in 0..GRID_SIZE_X {
            // Mapear coordenadas da grid para a imagem
            let img_x = ((x as f32 / GRID_SIZE_X as f32) * img_width as f32) as u32;
            let img_y = ((z as f32 / GRID_SIZE_Z as f32) * img_height as f32) as u32;
            let img_x = img_x.min(img_width - 1);
            let img_y = img_y.min(img_height - 1);
            
            // Obter o valor grayscale (0-255)
            let pixel = perlin_img.get_pixel(img_x, img_y);
            let brightness = pixel[0] as f32 / 255.0; // Normalizado 0.0-1.0
            
            // Calcular a altura baseada no brilho (quanto mais claro, mais alto)
            let height = (brightness * GRID_SIZE_Y as f32) as u32;
            let height = height.min(GRID_SIZE_Y - 1);
            
            // Preencher os blocos até a altura calculada
            for y in 0..=height {
                let index = (z * GRID_SIZE_X * GRID_SIZE_Y + y * GRID_SIZE_X + x) as usize;
                grid_data[index] = 1;
            }
        }
    }

    let (octree_data, root_size) = octree::build_octree(
        &grid_data, 
        GRID_SIZE_X as usize, 
        GRID_SIZE_Y as usize, 
        GRID_SIZE_Z as usize
    );

    // Criar o Buffer de Octree
    let octree_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Octree Buffer"),
        contents: bytemuck::cast_slice(&octree_data),
        usage: wgpu::BufferUsages::STORAGE,
    });

    // --- CAMERA UNIFORM BUFFER ---
    let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Camera Buffer"),
        contents: bytemuck::cast_slice(&[camera_struct]),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    // --- GRID SIZE UNIFORM BUFFER ---
    let grid_uniform = GridUniform {
        size_x: root_size,
        size_y: root_size,
        size_z: root_size,
        _padding: 0,
    };
    let grid_size_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Grid Size Buffer"),
        contents: bytemuck::cast_slice(&[grid_uniform]),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    // --- COMPUTE PIPELINE SETUP ---
    let compute_shader = device.create_shader_module(wgpu::include_wgsl!("compute.wgsl"));
    let compute_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2,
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
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let mut compute_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        layout: &compute_bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&raytrace_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Buffer(octree_buffer.as_entire_buffer_binding()) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(camera_buffer.as_entire_buffer_binding()) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(grid_size_buffer.as_entire_buffer_binding()) },
        ],
        label: None,
    });
    let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Compute Pipeline"),
        layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&compute_bind_group_layout],
            push_constant_ranges: &[],
        })),
        module: &compute_shader,
        entry_point: "main",
    });

    // --- RENDER PIPELINE SETUP (Full Screen Quad) ---
    let display_shader = device.create_shader_module(wgpu::include_wgsl!("display.wgsl"));
    let render_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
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
        ],
    });
    let mut render_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        layout: &render_bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&raytrace_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
        ],
        label: None,
    });
    let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Render Pipeline"),
        layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&render_bind_group_layout],
            push_constant_ranges: &[],
        })),
        vertex: wgpu::VertexState { module: &display_shader, entry_point: "vs_main", buffers: &[] },
        fragment: Some(wgpu::FragmentState {
            module: &display_shader,
            entry_point: "fs_main",
            targets: &[Some(wgpu::ColorTargetState {
                format: config.format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
    });

    // --- EVENT LOOP ---
    event_loop.run(move |event, _target| {
        match event {
            Event::DeviceEvent { event: DeviceEvent::MouseMotion { delta }, .. } => {
                let sensitivity = 0.002;
                yaw += delta.0 as f32 * sensitivity;
                pitch -= delta.1 as f32 * sensitivity;

                // Limitar o pitch para não "dar mortal" (90 graus)
                pitch = pitch.clamp(-1.5, 1.5);
                // Calcular o vetor direção
                let forward = [
                    yaw.sin() * pitch.cos(),
                    pitch.sin(),
                    yaw.cos() * pitch.cos(),
                ];
                
                camera_struct.direction = [forward[0], forward[1], forward[2], 0.0];
                // Atualizar o buffer na GPU
                queue.write_buffer(&camera_buffer, 0, bytemuck::cast_slice(&[camera_struct]));
            }
            Event::WindowEvent { event, .. } => match event {
                WindowEvent::CloseRequested => _target.exit(),
                WindowEvent::KeyboardInput { event, ..} => {
                    if let winit::keyboard::PhysicalKey::Code(code) = event.physical_key {
                        if event.state == ElementState::Pressed {
                            keys_pressed.insert(code);
                            
                            // Alternar tela cheia com F
                            if code == KeyCode::KeyF {
                                is_fullscreen = !is_fullscreen;
                                if is_fullscreen {
                                    window.set_fullscreen(Some(winit::window::Fullscreen::Borderless(None)));
                                } else {
                                    window.set_fullscreen(None);
                                }
                            }
                        } else {
                            keys_pressed.remove(&code);
                        }
                    }
                }
                WindowEvent::Resized(new_size) => {
                    if new_size.width > 0 && new_size.height > 0 {
                        config.width = new_size.width;
                        config.height = new_size.height;
                        surface.configure(&device, &config);

                        let new_texture_extent = wgpu::Extent3d {
                            width: new_size.width,
                            height: new_size.height,
                            depth_or_array_layers: 1,
                        };
                        
                        let _raytrace_texture = device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("Raytrace Texture"),
                            size: new_texture_extent,
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                        });
                        
                        let new_view = _raytrace_texture.create_view(&wgpu::TextureViewDescriptor::default());

                        compute_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                            layout: &compute_bind_group_layout,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&new_view) },
                                wgpu::BindGroupEntry { binding: 1, resource: octree_buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: camera_buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: grid_size_buffer.as_entire_binding() },
                            ],
                            label: None,
                        });

                        render_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                            layout: &render_bind_group_layout,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&new_view) },
                                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
                            ],
                            label: None,
                        });
                    }
                }
                WindowEvent::RedrawRequested => {
                    let frame = match surface.get_current_texture() {
                        Ok(f) => f,
                        Err(wgpu::SurfaceError::Outdated) => return,
                        Err(e) => {
                            eprintln!("{:?}", e);
                            return;
                        }
                    };
                    let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { 
                            label: Some("Compute Pass"),
                            ..Default::default()
                        });
                        cpass.set_pipeline(&compute_pipeline);
                        cpass.set_bind_group(0, &compute_bind_group, &[]);

                        let workgroup_size = 16;
                        let dispatch_x = (config.width + workgroup_size - 1) / workgroup_size;
                        let dispatch_y = (config.height + workgroup_size - 1) / workgroup_size;

                        cpass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
                    }

                    {
                        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("Render Pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            ..Default::default()
                        });
                        rpass.set_pipeline(&render_pipeline);
                        rpass.set_bind_group(0, &render_bind_group, &[]);
                        rpass.draw(0..3, 0..1);
                    }

                    queue.submit(std::iter::once(encoder.finish()));
                    frame.present();
                }
                _ => {}
            },
            Event::AboutToWait => {
                let now = Instant::now();
                let delta_time = now.duration_since(last_frame_time).as_secs_f32();
                last_frame_time = now;

                let mut move_vec = [0.0f32; 3];

                // Vetores de direção atualizados pelo mouse
                let forward = [camera_struct.direction[0], 0.0, camera_struct.direction[2]];
                let right = [-forward[2], 0.0, forward[0]];

                let speed = 50.0;
                let mut moved = false;

                if keys_pressed.contains(&KeyCode::KeyW) {
                    move_vec[0] += forward[0];
                    move_vec[2] += forward[2];
                    moved = true;
                }
                if keys_pressed.contains(&KeyCode::KeyS) {
                    move_vec[0] -= forward[0];
                    move_vec[2] -= forward[2];
                    moved = true;
                }
                if keys_pressed.contains(&KeyCode::KeyD) {
                    move_vec[0] -= right[0];
                    move_vec[2] -= right[2];
                    moved = true;
                }
                if keys_pressed.contains(&KeyCode::KeyA) {
                    move_vec[0] += right[0];
                    move_vec[2] += right[2];
                    moved = true;
                }
                if keys_pressed.contains(&KeyCode::Space) {
                    camera_struct.position[1] += speed*delta_time;
                    moved = true;
                }
                if keys_pressed.contains(&KeyCode::ShiftLeft) {
                    camera_struct.position[1] -= speed*delta_time;
                    moved = true;
                }
                if keys_pressed.contains(&KeyCode::Escape) {
                    _target.exit();
                }

                if move_vec != [0.0f32; 3] {
                    let length = (move_vec[0] * move_vec[0] + move_vec[2] * move_vec[2]).sqrt();
                    if length > 0.0 {
                        move_vec[0] /= length;
                        move_vec[2] /= length;
                    }
                    camera_struct.position[0] += move_vec[0] * speed * delta_time;
                    camera_struct.position[2] += move_vec[2] * speed * delta_time;
                }

                if moved {
                    queue.write_buffer(&camera_buffer, 0, bytemuck::cast_slice(&[camera_struct]));
                }

                window.request_redraw();
            }
            _ => {}
        }
    }).unwrap();
}

fn main() {
    pollster::block_on(run());
}