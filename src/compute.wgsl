struct Camera {
    position: vec4<f32>,
    direction: vec4<f32>,
};

struct GridSize {
    size_x: u32,
    size_y: u32,
    size_z: u32,
};

@group(0) @binding(0) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<storage, read> grid: array<u32>; // Voxel grid empacotado (4 u8 por u32)
@group(0) @binding(2) var<uniform> camera: Camera;
@group(0) @binding(3) var<uniform> grid_size: GridSize;

fn get_voxel(p: vec3<i32>) -> u32 {
    if (p.x < 0 || p.x >= i32(grid_size.size_x) || 
        p.y < 0 || p.y >= i32(grid_size.size_y) || 
        p.z < 0 || p.z >= i32(grid_size.size_z)) {
        return 0u;
    }
    
    // Cada u32 contém 4 voxels u8
    let voxel_index = u32(p.z) * grid_size.size_x * grid_size.size_y + u32(p.y) * grid_size.size_x + u32(p.x);
    let word_index = voxel_index / 4u;
    let byte_offset = voxel_index % 4u;
    let word = grid[word_index];
    
    // Extrair o byte correto
    return (word >> (byte_offset * 8u)) & 0xFFu;
}

fn intersect_aabb(ray_orig: vec3<f32>, ray_dir: vec3<f32>) -> f32 {
    let grid_min = vec3<f32>(0.0, 0.0, 0.0);
    let grid_max = vec3<f32>(f32(grid_size.size_x), f32(grid_size.size_y), f32(grid_size.size_z));
    
    let t_min = (grid_min - ray_orig) / ray_dir;
    let t_max = (grid_max - ray_orig) / ray_dir;
    let t1 = min(t_min, t_max);
    let t2 = max(t_min, t_max);
    let t_near = max(t1.x, max(t1.y, t1.z));
    let t_far = min(t2.x, min(t2.y, t2.z));
    
    if (t_near > t_far || t_far < 0.0) { return -1.0; }
    return max(t_near, 0.0); // Se estiver dentro, retorna 0
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(output_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }

    // --- Setup do Raio (igual ao anterior) ---
    let uv = (vec2<f32>(id.xy) / vec2<f32>(size)) * 2.0 - 1.0;
    let aspect_ratio = f32(size.x) / f32(size.y);
    let forward = normalize(camera.direction.xyz);
    let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), forward));
    let up = cross(forward, right);
    let ray_dir = normalize(forward + uv.x * aspect_ratio * right - uv.y * up);
    var ray_origin = camera.position.xyz;

    // --- Pular para a borda da grade ---
    let t_entry = intersect_aabb(ray_origin, ray_dir);
    if (t_entry < 0.0) {
        textureStore(output_texture, id.xy, vec4<f32>(0.05, 0.05, 0.1, 1.0));
        return;
    }
    
    // Move o início do raio para onde ele toca a grade (com um pequeno offset de segurança)
    let start_pos = ray_origin + ray_dir * (t_entry + 0.0001);
    var map_pos = vec3<i32>(floor(start_pos));
    
    // --- Algoritmo Amanatides & Woo ---
    let delta_t = abs(1.0 / ray_dir);
    var step_dir = vec3<i32>(sign(ray_dir));
    
    // Distância até a próxima face (t_max)
    var t_max = (vec3<f32>(map_pos) + max(vec3<f32>(0.0), vec3<f32>(step_dir)) - start_pos) * (1.0 / ray_dir);
    // Se a direção for negativa, o t_max precisa ser ajustado (WGSL abs/sign ajuda)
    t_max = abs(t_max); 

    var hit = false;
    var side = 0;

    for (var i = 0; i < i32(grid_size.size_x)*2; i++) {
        let voxel = get_voxel(map_pos);
        if (voxel > 0u) {
            hit = true;
            break;
        }

        // DDA Step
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
        
        // Se sair da grade, para
        if (map_pos.x < 0 || map_pos.x >= i32(grid_size.size_x) || 
            map_pos.y < 0 || map_pos.y >= i32(grid_size.size_y) || 
            map_pos.z < 0 || map_pos.z >= i32(grid_size.size_z)) {
            break;
        }
    }

    // --- Shading ---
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