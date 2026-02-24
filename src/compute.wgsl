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
@group(0) @binding(1) var<storage, read> octree: array<u32>;
@group(0) @binding(2) var<uniform> camera: Camera;
@group(0) @binding(3) var<uniform> grid_size: GridSize;

fn intersect_aabb(ray_orig: vec3<f32>, ray_dir: vec3<f32>) -> vec2<f32> {
    let t_min = (vec3<f32>(0.0) - ray_orig) / ray_dir;
    let t_max = (vec3<f32>(f32(grid_size.size_x)) - ray_orig) / ray_dir;
    let t1 = min(t_min, t_max);
    let t2 = max(t_min, t_max);
    let t_near = max(t1.x, max(t1.y, t1.z));
    let t_far = min(t2.x, min(t2.y, t2.z));
    
    if (t_near > t_far || t_far < 0.0) { return vec2<f32>(-1.0, -1.0); }
    return vec2<f32>(max(t_near, 0.0), t_far);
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
    let ray_origin = camera.position.xyz;

    let t_bounds = intersect_aabb(ray_origin, ray_dir);
    if (t_bounds.x < 0.0) {
        textureStore(output_texture, id.xy, vec4<f32>(0.05, 0.05, 0.1, 1.0));
        return;
    }

    var t = t_bounds.x;
    let t_exit_max = t_bounds.y;
    let inv_dir = 1.0 / ray_dir;

    var hit = false;
    var hit_color = vec3<f32>(0.0);
    var hit_normal = vec3<f32>(0.0);

    // Loop de Raymarching Hierárquico
    for (var step = 0; step < 150; step++) {
        if (t >= t_exit_max) { break; }

        let p = ray_origin + ray_dir * t;
        
        // Pequeno avanço para não prender na parede de cubos vizinhos
        let sample_p = p + ray_dir * 0.01; 

        var node_idx = 0u;
        var node_pos = vec3<f32>(0.0);
        var node_size = f32(grid_size.size_x);

        // Descer na árvore
        for (var depth = 0; depth < 12; depth++) {
            let val = octree[node_idx];

            if (val == 0u) {
                // Vazio! A mágica acontece aqui: o loop descobre a região vazia e sai.
                break;
            }

            if ((val & 0x80000000u) != 0u) {
                // Sólido!
                hit = true;
                // Extrai a cor (R, G, B em bytes)
                let r = f32((val >> 16u) & 0xFFu) / 255.0;
                let g = f32((val >> 8u) & 0xFFu) / 255.0;
                let b = f32(val & 0xFFu) / 255.0;
                hit_color = vec3<f32>(r, g, b);

                // Cálculo de Normal elegante (Acha a face do AABB em que batemos)
                let center = node_pos + vec3<f32>(node_size * 0.5);
                let local_p = sample_p - center;
                let abs_p = abs(local_p);
                if (abs_p.x > abs_p.y && abs_p.x > abs_p.z) {
                    hit_normal = vec3<f32>(-sign(ray_dir.x), 0.0, 0.0);
                } else if (abs_p.y > abs_p.z) {
                    hit_normal = vec3<f32>(0.0, -sign(ray_dir.y), 0.0);
                } else {
                    hit_normal = vec3<f32>(0.0, 0.0, -sign(ray_dir.z));
                }
                break;
            }

            // Nó Interno: Decidir para qual dos 8 filhos ir
            node_size *= 0.5;
            var child_idx = 0u;
            if (sample_p.x >= node_pos.x + node_size) { child_idx |= 1u; node_pos.x += node_size; }
            if (sample_p.y >= node_pos.y + node_size) { child_idx |= 2u; node_pos.y += node_size; }
            if (sample_p.z >= node_pos.z + node_size) { child_idx |= 4u; node_pos.z += node_size; }

            node_idx = val + child_idx; // 'val' é o ponteiro para os filhos
        }

        if (hit) { break; }

        // PULAR O VAZIO: Calcula a distância para sair DESTE nó (pequeno ou gigante)
        let t1 = (node_pos - ray_origin) * inv_dir;
        let t2 = ((node_pos + vec3<f32>(node_size)) - ray_origin) * inv_dir;
        let t_max_vec = max(t1, t2);
        
        let dist_to_exit = min(t_max_vec.x, min(t_max_vec.y, t_max_vec.z));
        t = max(t + 0.01, dist_to_exit);
    }

    if (hit) {
        // Iluminação simples baseada na Normal calculada
        let light_dir = normalize(vec3<f32>(0.8, 1.0, 0.5));
        let diff = max(dot(hit_normal, light_dir), 0.1);
        textureStore(output_texture, id.xy, vec4<f32>(hit_color * diff, 1.0));
    } else {
        textureStore(output_texture, id.xy, vec4<f32>(0.05, 0.05, 0.1, 1.0));
    }
}