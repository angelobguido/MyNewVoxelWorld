struct Camera {
    position: vec4<f32>,
    direction: vec4<f32>,
};

@group(0) @binding(0) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<storage, read> grid: array<u32>; // Voxel grid (!=0 = preenchido, 0 = vazio)
@group(0) @binding(2) var<uniform> camera: Camera;

const GRID_SIZE: u32 = 32u;

fn get_voxel(p: vec3<i32>) -> u32 {
    if (p.x < 0 || p.x >= i32(GRID_SIZE) || 
        p.y < 0 || p.y >= i32(GRID_SIZE) || 
        p.z < 0 || p.z >= i32(GRID_SIZE)) {
        return 0u;
    }
    return grid[u32(p.z) * GRID_SIZE * GRID_SIZE + u32(p.y) * GRID_SIZE + u32(p.x)];
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(output_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }

    let uv = (vec2<f32>(id.xy) / vec2<f32>(size)) * 2.0 - 1.0;
    let aspect_ratio = f32(size.x) / f32(size.y);
    
    // Configuração do Raio
    let forward = normalize(camera.direction.xyz);
    let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), forward));
    let up = cross(forward, right);
    let ray_dir = normalize(forward + uv.x * aspect_ratio * right - uv.y * up);
    let ray_origin = camera.position.xyz;

    // --- FASE DE INICIALIZAÇÃO (Amanatides & Woo) ---
    var map_pos = vec3<i32>(floor(ray_origin));
    
    let delta_t = abs(1.0 / ray_dir);
    
    var step_dir = vec3<i32>(0);
    var t_max = vec3<f32>(0.0);

    // Determinar direções e t_max inicial
    if (ray_dir.x < 0.0) {
        step_dir.x = -1;
        t_max.x = (ray_origin.x - f32(map_pos.x)) * delta_t.x;
    } else {
        step_dir.x = 1;
        t_max.x = (f32(map_pos.x) + 1.0 - ray_origin.x) * delta_t.x;
    }

    if (ray_dir.y < 0.0) {
        step_dir.y = -1;
        t_max.y = (ray_origin.y - f32(map_pos.y)) * delta_t.y;
    } else {
        step_dir.y = 1;
        t_max.y = (f32(map_pos.y) + 1.0 - ray_origin.y) * delta_t.y;
    }

    if (ray_dir.z < 0.0) {
        step_dir.z = -1;
        t_max.z = (ray_origin.z - f32(map_pos.z)) * delta_t.z;
    } else {
        step_dir.z = 1;
        t_max.z = (f32(map_pos.z) + 1.0 - ray_origin.z) * delta_t.z;
    }

    // --- FASE INCREMENTAL ---
    var hit = false;
    var side = 0; // Para shading simples depois
    
    // Limite de passos para não travar a GPU
    for (var i = 0; i < 100; i++) {
        if (get_voxel(map_pos) > 0u) {
            hit = true;
            break;
        }

        if (t_max.x < t_max.y) {
            if (t_max.x < t_max.z) {
                t_max.x += delta_t.x;
                map_pos.x += step_dir.x;
                side = 0;
            } else {
                t_max.z += delta_t.z;
                map_pos.z += step_dir.z;
                side = 2;
            }
        } else {
            if (t_max.y < t_max.z) {
                t_max.y += delta_t.y;
                map_pos.y += step_dir.y;
                side = 1;
            } else {
                t_max.z += delta_t.z;
                map_pos.z += step_dir.z;
                side = 2;
            }
        }
    }

    // Shading simples
    var color = vec3<f32>(0.05, 0.05, 0.1); // Background
    if (hit) {
        if (side == 0) { color = vec3<f32>(0.8, 0.2, 0.2); }
        if (side == 1) { color = vec3<f32>(0.2, 0.8, 0.2); }
        if (side == 2) { color = vec3<f32>(0.2, 0.2, 0.8); }
        
        // Simular profundidade básica
        let dist = min(t_max.x, min(t_max.y, t_max.z));
        color = color * (1.0 / (1.0 + dist * 0.05));
    }

    textureStore(output_texture, id.xy, vec4<f32>(color, 1.0));
}