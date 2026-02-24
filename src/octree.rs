pub fn build_octree(
    grid: &[u8],
    dim_x: usize,
    dim_y: usize,
    dim_z: usize,
) -> (Vec<u32>, u32) {
    let root_size = 512; // A próxima potência de 2 que cobre seu mapa
    
    // O array linear que vai para a GPU. Começa com 1 nó (a raiz).
    let mut tree = vec![0u32]; 

    println!("Construindo Octree... Isso pode levar 1 ou 2 segundos.");
    let root_val = build_node(0, 0, 0, root_size, grid, dim_x, dim_y, dim_z, &mut tree);
    tree[0] = root_val;
    
    println!("Octree gerada com {} nós ({} MB)", tree.len(), (tree.len() * 4) / 1024 / 1024);
    
    (tree, root_size as u32)
}

fn build_node(
    x: usize, y: usize, z: usize, size: usize,
    grid: &[u8], dim_x: usize, dim_y: usize, dim_z: usize,
    tree: &mut Vec<u32>,
) -> u32 {
    // 1. Se estiver totalmente fora do seu mapa de ruído, é vazio
    if x >= dim_x || y >= dim_y || z >= dim_z {
        return 0;
    }

    // 2. Base da recursão: chegamos no menor voxel (tamanho 1)
    if size == 1 {
        let idx = z * dim_x * dim_y + y * dim_x + x;
        if grid[idx] > 0 {
            // É sólido! Vamos pintar de verde a grama e cinza a pedra
            let color = if y < 80 { 0x0022AA22 } else { 0x00AAAAAA };
            return 0x80000000 | color; // Bit mais alto ligado = SÓLIDO
        } else {
            return 0; // Vazio
        }
    }

    // 3. Checagem de bloco: O bloco é todo sólido, todo vazio ou misto?
    let mut all_empty = true;
    let mut all_solid = true;
    
    let max_x = (x + size).min(dim_x);
    let max_y = (y + size).min(dim_y);
    let max_z = (z + size).min(dim_z);

    for cz in z..max_z {
        for cy in y..max_y {
            for cx in x..max_x {
                let idx = cz * dim_x * dim_y + cy * dim_x + cx;
                if grid[idx] == 0 { all_solid = false; } else { all_empty = false; }
                if !all_empty && !all_solid { break; }
            }
            if !all_empty && !all_solid { break; }
        }
        if !all_empty && !all_solid { break; }
    }

    if all_empty { return 0; }
    if all_solid { 
        let color = if y < 80 { 0x0022AA22 } else { 0x00AAAAAA };
        return 0x80000000 | color; 
    }

    // 4. É MISTO! Vamos criar 8 filhos na árvore
    let child_ptr = tree.len() as u32;
    tree.resize(tree.len() + 8, 0); // Aloca espaço para os 8 filhos juntos
    
    let half = size / 2;
    for i in 0..8 {
        let cx = x + (i & 1) * half;
        let cy = y + ((i >> 1) & 1) * half;
        let cz = z + ((i >> 2) & 1) * half;
        
        let child_val = build_node(cx, cy, cz, half, grid, dim_x, dim_y, dim_z, tree);
        tree[child_ptr as usize + i] = child_val;
    }

    // Retorna o ponteiro (índice) para os filhos. (O bit mais alto é 0, logo é Interno)
    child_ptr
}