//! Pure-Rust 2D normalized geometry helpers (Point-in-Polygon, polygon area, line crossing).

/// Ray-casting point-in-polygon check on normalized `[0..1]` coordinates.
pub fn point_in_polygon(pt: (f32, f32), poly: &[[f32; 2]]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let (px, py) = pt;
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        let intersect = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Signed shoelace area of a 2D polygon.
pub fn polygon_area(poly: &[[f32; 2]]) -> f32 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for i in 0..poly.len() {
        let p1 = poly[i];
        let p2 = poly[(i + 1) % poly.len()];
        sum += p1[0] * p2[1] - p2[0] * p1[1];
    }
    (sum * 0.5).abs()
}

/// Validate polygon coordinates are finite `[0..1]` and area > 1e-5.
pub fn validate_polygon(poly: &[[f32; 2]]) -> Result<(), String> {
    if poly.len() < 3 {
        return Err("Poligon en az 3 kose noktasina sahip olmalidir.".into());
    }
    for p in poly {
        if !p[0].is_finite()
            || !p[1].is_finite()
            || !(0.0..=1.0).contains(&p[0])
            || !(0.0..=1.0).contains(&p[1])
        {
            return Err("Poligon koordinatlari [0.0, 1.0] araliginda olmalidir.".into());
        }
    }
    if polygon_area(poly) <= 1e-5 {
        return Err("Poligon alani cok kucuk veya dejenere.".into());
    }
    Ok(())
}

/// Check if segment `p1 -> p2` crosses gate segment `a -> b`, returning signed cross side (`>0` = left, `<0` = right).
pub fn segment_crossing_sign(
    p1: (f32, f32),
    p2: (f32, f32),
    a: (f32, f32),
    b: (f32, f32),
) -> Option<f32> {
    let s1 = cross_2d(a, b, p1);
    let s2 = cross_2d(a, b, p2);
    if (s1 > 0.0 && s2 > 0.0) || (s1 < 0.0 && s2 < 0.0) || (s1 == 0.0 && s2 == 0.0) {
        return None;
    }
    let s3 = cross_2d(p1, p2, a);
    let s4 = cross_2d(p1, p2, b);
    if (s3 > 0.0 && s4 > 0.0) || (s3 < 0.0 && s4 < 0.0) {
        return None;
    }
    Some(s2 - s1)
}

fn cross_2d(a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> f32 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}
