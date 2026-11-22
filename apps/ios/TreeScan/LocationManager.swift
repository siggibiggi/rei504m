import CoreLocation
import Foundation

/// GPS position of the phone, saved with every tree.
final class LocationManager: NSObject, ObservableObject, CLLocationManagerDelegate {
    private let manager = CLLocationManager()
    @Published var last: CLLocation?

    override init() {
        super.init()
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyBest
    }

    func start() {
        manager.requestWhenInUseAuthorization()
        manager.startUpdatingLocation()
    }

    /// The last known position, if it is under 2 minutes old (older: probably another place), as on Android.
    var recent: (latitude: Double, longitude: Double)? {
        guard let l = last, l.horizontalAccuracy >= 0, Date().timeIntervalSince(l.timestamp) <= 120 else { return nil }
        return (l.coordinate.latitude, l.coordinate.longitude)
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        let status = manager.authorizationStatus
        if status == .authorizedWhenInUse || status == .authorizedAlways {
            manager.startUpdatingLocation()
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        last = locations.last
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        // No GPS fix: the tree is saved without a position.
    }
}
