import Foundation
import OnnxRuntimeBindings

/// Siggi's light trunk mask model (US22), the same trunk_strip_light.onnx file as the Android app, run with ONNX
/// Runtime on 2 CPU threads (as on Android: the rest of the processor is left to ARKit's tracking).
/// Input "photo": float32, 1 x 3 x H x 96 (RGB, ImageNet mean and std). Output "logits": one score per pixel,
/// H x 96; trunk = score > 0.
final class OnnxTrunkModel: TrunkModel {
    enum ModelError: LocalizedError {
        case missingFile
        case noOutput

        var errorDescription: String? {
            switch self {
            case .missingFile: return "trunk_strip_light.onnx is not in the app"
            case .noOutput: return "the model gave no answer"
            }
        }
    }

    private let env: ORTEnv
    private let session: ORTSession

    /// The model file inside the app.
    convenience init() throws {
        guard let path = Bundle.main.path(forResource: "trunk_strip_light", ofType: "onnx") else {
            throw ModelError.missingFile
        }
        try self.init(path: path)
    }

    init(path: String) throws {
        env = try ORTEnv(loggingLevel: ORTLoggingLevel.warning)
        let options = try ORTSessionOptions()
        try options.setIntraOpNumThreads(2)
        session = try ORTSession(env: env, modelPath: path, sessionOptions: options)
    }

    func logits(input: [Float], height: Int, width: Int) throws -> [Float] {
        let data = input.withUnsafeBufferPointer { NSMutableData(bytes: $0.baseAddress, length: $0.count * MemoryLayout<Float>.size) }
        let tensor = try ORTValue(tensorData: data, elementType: ORTTensorElementDataType.float,
                                  shape: [1, 3, NSNumber(value: height), NSNumber(value: width)])
        let outputs = try session.run(withInputs: ["photo": tensor], outputNames: ["logits"], runOptions: nil)
        guard let output = outputs["logits"] else { throw ModelError.noOutput }
        let raw = try output.tensorData() as Data
        return raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
}
