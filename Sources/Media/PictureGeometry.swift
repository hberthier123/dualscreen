import CoreGraphics

public enum PictureGeometry {
    public static func rect(source: CGSize, canvas: CGSize) -> CGRect {
        guard source.width > 0, source.height > 0, canvas.width > 0, canvas.height > 0 else { return .zero }
        let scale = min(canvas.width / source.width, canvas.height / source.height)
        let w = source.width * scale
        let h = source.height * scale
        return CGRect(x: (canvas.width - w) / 2, y: (canvas.height - h) / 2, width: w, height: h)
    }
    public static func desktop(normalized p: CGPoint, desktop d: CGRect, canvas: CGSize) -> CGPoint? {
        let r = rect(source: d.size, canvas: canvas)
        let point = CGPoint(x: p.x * canvas.width, y: p.y * canvas.height)
        guard !r.isEmpty, point.x >= r.minX, point.y >= r.minY, point.x <= r.maxX, point.y <= r.maxY else { return nil }
        return CGPoint(
            x: d.minX + (point.x - r.minX) / r.width * (d.width - 1),
            y: d.minY + (point.y - r.minY) / r.height * (d.height - 1))
    }
    public static func normalized(desktop p: CGPoint, bounds d: CGRect, canvas: CGSize) -> CGPoint {
        let r = rect(source: d.size, canvas: canvas)
        return CGPoint(
            x: (r.minX + (p.x - d.minX) / max(1, d.width - 1) * r.width) / canvas.width,
            y: (r.minY + (p.y - d.minY) / max(1, d.height - 1) * r.height) / canvas.height)
    }
}
