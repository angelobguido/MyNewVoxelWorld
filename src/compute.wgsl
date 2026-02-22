struct Camera {
    position: vec4<f32>,
    direction: vec4<f32>,
};

@group(0) @binding(0) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<storage, read> grid: array<u32>; // Voxel grid (!=0 = preenchido, 0 = vazio)
@group(0) @binding(2) var<uniform> camera: Camera;

const GRID_MIN: f32 = 0.0;
const GRID_MAX: f32 = 32.0; // GRID_SIZE
const GRID_SIZE: u32 = 32u;

fn get_voxel(p: vec3<i32>) -> u32 {
    if (p.x < 0 || p.x >= i32(GRID_SIZE) || 
        p.y < 0 || p.y >= i32(GRID_SIZE) || 
        p.z < 0 || p.z >= i32(GRID_SIZE)) {
        return 0u;
    }
    return grid[u32(p.z) * GRID_SIZE * GRID_SIZE + u32(p.y) * GRID_SIZE + u32(p.x)];
}

fn intersect_aabb(ray_orig: vec3<f32>, ray_dir: vec3<f32>) -> f32 {
    let t_min = (vec3<f32>(GRID_MIN) - ray_orig) / ray_dir;
    let t_max = (vec3<f32>(GRID_MAX) - ray_orig) / ray_dir;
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

    for (var i = 0; i < 128; i++) {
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
        if (map_pos.x < 0 || map_pos.x >= i32(GRID_SIZE) || map_pos.y < 0 || map_pos.y >= i32(GRID_SIZE) || map_pos.z < 0 || map_pos.z >= i32(GRID_SIZE)) {
            break;
        }
    }

    // --- Shading ---
    if (hit) {
        var n: vec3<f32>;
        if (side == 0) {
            n = vec3<f32>(f32(-step_dir.x), 0.0, 0.0);
        } else if (side == 1) {
            n = vec3<f32>(0.0, f32(-step_dir.y), 0.0);
        } else {
            n = vec3<f32>(0.0, 0.0, f32(-step_dir.z));
        }
        
        let light_dir = normalize(vec3<f32>(0.5, 1.0, 0.3));
        let diff = max(dot(n, light_dir), 0.2);
        
        textureStore(output_texture, id.xy, vec4<f32>(vec3<f32>(0.7, 0.6, 0.5) * diff, 1.0));
    } else {
        textureStore(output_texture, id.xy, vec4<f32>(0.05, 0.05, 0.1, 1.0));
    }
}