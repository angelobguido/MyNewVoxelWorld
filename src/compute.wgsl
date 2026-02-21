struct Sphere {
    center: vec3<f32>,
    radius: f32,
    color: vec3<f32>,
    padding: f32,
};

struct Camera {
    position: vec4<f32>,
    direction: vec4<f32>,
};

@group(0) @binding(0) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<storage, read> spheres: array<Sphere>;
@group(0) @binding(2) var<uniform> camera: Camera;

// Função auxiliar de intersecção (Ray-Sphere)
fn ray_sphere_intersect(ray_origin: vec3<f32>, ray_dir: vec3<f32>, sphere: Sphere) -> f32 {
    let oc = ray_origin - sphere.center;
    let b = dot(oc, ray_dir);
    let c = dot(oc, oc) - sphere.radius * sphere.radius;
    let h = b * b - c;
    if (h < 0.0) { return -1.0; }
    return -b - sqrt(h);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(output_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    
    // Coordenadas de tela (-1 a 1)
    let uv = (vec2<f32>(id.xy) / vec2<f32>(size)) * 2.0 - 1.0;
    
    // Raio primário simples (câmera no 0,0,0 olhando para Z+)
    let ray_origin = camera.position.xyz;
    let forward = normalize(camera.direction.xyz);

    // Criar vetores "right" e "up" ortogonais ao forward
    let world_up = vec3<f32>(0.0, 1.0, 0.0);
    let right = normalize(cross(world_up, forward));
    let up = cross(forward, right);

    // Calcular a direção do raio baseada no UV
    let aspect_ratio = f32(size.x) / f32(size.y);
    let ray_dir = normalize(
        forward + 
        uv.x * aspect_ratio * right + 
        -uv.y * up
    );

    var final_color = vec3<f32>(0.05, 0.05, 0.1); // Cor do fundo (escuro)
    var closest_t = 10000.0;

    // Loop pelas esferas que enviamos do Rust!
    for (var i = 0u; i < arrayLength(&spheres); i++) {
        let t = ray_sphere_intersect(ray_origin, ray_dir, spheres[i]);
        if (t > 0.0 && t < closest_t) {
            closest_t = t;
            // Shading básico (N dot L)
            let hit_point = ray_origin + ray_dir * t;
            let normal = normalize(hit_point - spheres[i].center);
            let light_dir = normalize(vec3<f32>(1.0, 1.0, -1.0));
            let diff = max(dot(normal, light_dir), 0.1);
            final_color = spheres[i].color * diff;
        }
    }

    textureStore(output_texture, id.xy, vec4<f32>(final_color, 1.0));
}