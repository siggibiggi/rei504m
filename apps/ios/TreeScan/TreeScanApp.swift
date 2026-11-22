import SwiftUI

@main
struct TreeScanApp: App {
    @StateObject private var settings: AppSettings
    @StateObject private var location: LocationManager
    @StateObject private var engine: MeasureEngine
    private let store: TreeStore

    init() {
        let settings = AppSettings()
        let location = LocationManager()
        let store = TreeStore()
        _settings = StateObject(wrappedValue: settings)
        _location = StateObject(wrappedValue: location)
        _engine = StateObject(wrappedValue: MeasureEngine(settings: settings, store: store, location: location))
        self.store = store
    }

    var body: some Scene {
        WindowGroup {
            MeasureView(engine: engine, store: store)
                .environmentObject(settings)
                .environmentObject(location)
        }
    }
}
