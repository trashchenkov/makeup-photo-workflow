import CoreVideo
import Foundation
import Vision

guard CommandLine.arguments.count == 3 else {
    throw CocoaError(.fileReadInvalidFileName)
}
let image = URL(fileURLWithPath: CommandLine.arguments[1])
let maskURL = URL(fileURLWithPath: CommandLine.arguments[2])
let face = VNDetectFaceLandmarksRequest()
face.revision = VNDetectFaceLandmarksRequestRevision3
let person = VNGeneratePersonSegmentationRequest()
person.qualityLevel = .balanced
person.outputPixelFormat = kCVPixelFormatType_OneComponent8
let hands = VNDetectHumanHandPoseRequest()
hands.maximumHandCount = 2
let handler = VNImageRequestHandler(url: image, orientation: .up)
try handler.perform([face])
try handler.perform([person])
try handler.perform([hands])

if let buffer = person.results?.first?.pixelBuffer {
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
    let stride = CVPixelBufferGetBytesPerRow(buffer)
    if let ptr = CVPixelBufferGetBaseAddress(buffer)?.assumingMemoryBound(to: UInt8.self) {
        var data = Data("P5\n\(w) \(h)\n255\n".utf8)
        for y in 0..<h { data.append(ptr.advanced(by: y * stride), count: w) }
        try data.write(to: maskURL)
    }
}

let faces = face.results ?? []
var output: [String: Any] = ["face_count": faces.count]
output["hand_points"] = (hands.results ?? []).flatMap { observation -> [[CGFloat]] in
    guard let points = try? observation.recognizedPoints(.all) else { return [] }
    return points.values.filter { $0.confidence >= 0.32 }
        .map { [$0.location.x, 1.0 - $0.location.y] }
}
if faces.count == 1, let observation = faces.first, let lm = observation.landmarks {
    let box = observation.boundingBox
    let regions = [
        "contour": lm.faceContour, "left_eye": lm.leftEye, "right_eye": lm.rightEye,
        "left_brow": lm.leftEyebrow, "right_brow": lm.rightEyebrow,
        "nose": lm.nose, "lips": lm.outerLips
    ]
    for (name, region) in regions {
        if let region {
            output[name] = region.normalizedPoints.map { p in
                [box.minX + p.x * box.width, 1.0 - (box.minY + p.y * box.height)]
            }
        }
    }
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: output))
