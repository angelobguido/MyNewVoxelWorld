struct Camera {
    position: vec4<f32>,
    direction: vec4<f32>,
};

struct GridSize {
    size_x: u32,
    size_y: u32,
    size_z: u32,
};

struct RayHit {
    hit: bool,
    t: f32,
    color: vec3<f32>,
    normal: vec3<f32>,
};

@group(0) @binding(0) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<storage, read> octree: array<u32>;
@group(0) @binding(2) var<uniform> camera: Camera;
@group(0) @binding(3) var<uniform> grid_size: GridSize;

// Constantes de Iluminação
const SUN_DIR = vec3<f32>(0.512148, 0.819437, 0.204859); 
const SKY_COLOR = vec3<f32>(0.4, 0.6, 1.0);
const AMBIENT_LIGHT = 0.15;

fn intersect_aabb(ray_orig: vec3<f32>, ray_dir: vec3<f32>, size: f32) -> vec2<f32> {
    let t_min = (vec3<f32>(0.0) - ray_orig) / ray_dir;
    let t_max = (vec3<f32>(size) - ray_orig) / ray_dir;
    let t1 = min(t_min, t_max);
    let t2 = max(t_min, t_max);
    let t_near = max(t1.x, max(t1.y, t1.z));
    let t_far = min(t2.x, min(t2.y, t2.z));
    return vec2<f32>(max(t_near, 0.0), t_far);
}

// Função centralizada de Raymarching na Octree
fn cast_ray(ray_origin: vec3<f32>, ray_dir: vec3<f32>, max_dist: f32) -> RayHit {
    var res: RayHit;
    res.hit = false;

    let t_bounds = intersect_aabb(ray_origin, ray_dir, f32(grid_size.size_x));
    if (t_bounds.x > t_bounds.y || t_bounds.y < 0.0) { return res; }

    var t = t_bounds.x;
    let t_exit_max = min(t_bounds.y, max_dist);
    let inv_dir = 1.0 / ray_dir;

    // Loop de profundidade para o mundo de 4096 (log2 = 12 níveis)
    for (var step = 0; step < 200; step++) {
        if (t >= t_exit_max) { break; }

        let p = ray_origin + ray_dir * t;
        let sample_p = p + ray_dir * 0.001; 

        var node_idx = 0u;
        var node_pos = vec3<f32>(0.0);
        var node_size = f32(grid_size.size_x);

        // Travessia descendente
        for (var depth = 0; depth < 13; depth++) {
            let val = octree[node_idx];
            if (val == 0u) { break; } // Vazio

            if ((val & 0x80000000u) != 0u) { // Sólido
                res.hit = true;
                res.t = t;
                
                // Extração de Cor
                let r = f32((val >> 16u) & 0xFFu) / 255.0;
                let g = f32((val >> 8u) & 0xFFu) / 255.0;
                let b = f32(val & 0xFFu) / 255.0;
                res.color = vec3<f32>(r, g, b);

                // Cálculo de Normal
                let center = node_pos + vec3<f32>(node_size * 0.5);
                let local_p = sample_p - center;
                let abs_p = abs(local_p);
                if (abs_p.x > abs_p.y && abs_p.x > abs_p.z) {
                    res.normal = vec3<f32>(sign(local_p.x), 0.0, 0.0);
                } else if (abs_p.y > abs_p.z) {
                    res.normal = vec3<f32>(0.0, sign(local_p.y), 0.0);
                } else {
                    res.normal = vec3<f32>(0.0, 0.0, sign(local_p.z));
                }
                return res;
            }

            node_size *= 0.5;
            var child_idx = 0u;
            if (sample_p.x >= node_pos.x + node_size) { child_idx |= 1u; node_pos.x += node_size; }
            if (sample_p.y >= node_pos.y + node_size) { child_idx |= 2u; node_pos.y += node_size; }
            if (sample_p.z >= node_pos.z + node_size) { child_idx |= 4u; node_pos.z += node_size; }
            node_idx = (val & 0x7FFFFFFFu) + child_idx; 
        }

        let t_exit_node = (node_pos + select(vec3<f32>(0.0), vec3<f32>(node_size), ray_dir > vec3<f32>(0.0)) - ray_origin) * inv_dir;
        let dist_to_exit = min(t_exit_node.x, min(t_exit_node.y, t_exit_node.z));
        t = max(t + 0.01, dist_to_exit);
    }
    return res;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(output_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }

    let uv = (vec2<f32>(id.xy) / vec2<f32>(size)) * 2.0 - 1.0;
    let aspect_ratio = f32(size.x) / f32(size.y);
    let forward = normalize(camera.direction.xyz);
    let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), forward));
    let up = cross(forward, right);
    let ray_dir = normalize(forward + uv.x * aspect_ratio * right - uv.y * up);

    // 1. Raio Primário (Câmera)
    let hit_info = cast_ray(camera.position.xyz, ray_dir, 10000.0);

    if (hit_info.hit) {
        let hit_pos = camera.position.xyz + ray_dir * hit_info.t;
        
        // 2. Cálculo de Difusa (Lambert)
        var dot_sun = max(dot(hit_info.normal, SUN_DIR), 0.0);
        
        // 3. Shadow Ray (Verificar se há obstáculos entre o ponto e o sol)
        // Offset na normal para evitar "Shadow Acne"
        let shadow_orig = hit_pos + hit_info.normal * 0.2;
        let shadow_hit = cast_ray(shadow_orig, SUN_DIR, 5000.0);
        
        var shadow_factor = 1.0;
        if (shadow_hit.hit) {
            shadow_factor = 0.0; // Está na sombra
        }

        // 4. Composição Final da Cor
        let light = (dot_sun * shadow_factor) + AMBIENT_LIGHT;
        
        // Efeito de Névoa (Fog) para dar profundidade
        let fog_factor = exp(-hit_info.t * 0.0002);
        let final_color = mix(SKY_COLOR, hit_info.color * light, fog_factor);
        
        textureStore(output_texture, id.xy, vec4<f32>(final_color, 1.0));
        //textureStore(output_texture, id.xy, vec4<f32>(hit_info.normal * 0.5 + 0.5, 1.0));
    } else {
        // Cor do Céu com Gradiente simples
        let sky_grad = max(0.0, ray_dir.y * 0.5 + 0.5);
        textureStore(output_texture, id.xy, vec4<f32>(mix(vec3<f32>(1.0), SKY_COLOR, sky_grad), 1.0));
    }
}