import Foundation

/// One saved tree (walk-around measurement: camera positions and photos, no depth). The same fields as TreeRecord in
/// the Android app.
struct TreeRecord: Identifiable, Equatable {
    var time: String
    var dbhCm: Double
    var fitRmsCm: Double       // how far the edge lines miss the fitted circle (quality)
    var distanceM: Double      // from the last camera place to the trunk centre
    var places: Int            // walk-around places used in the circle fit
    var spanDeg: Double        // how far around the trunk the photos were taken
    var quickDbhCm: Double     // the quick one-photo estimate: off in both apps, always NaN (empty column)
    var lat: Double?
    var lon: Double?
    var note: String
    var photo: String
    var log: String            // the frame log's file name: also the tree's id
    var capture: String        // folder with the 7 photos and their cameras (Trees.json), "" if none
    var species = ""
    var tapeCm = Double.nan    // the user's tape value (DBH in cm), NaN if none
    var breastHeightM = 1.3
    var groundFound = false    // breast height placed from the ground (else the photo centre)

    var id: String { log }

    /// Good: walked 60 degrees or more with a tight fit and the ground found; OK: 30 degrees or more; Check: less.
    var quality: String { Self.qualityOf(spanDeg, fitRmsCm, groundFound) }

    static func qualityOf(_ spanDeg: Double, _ rmsCm: Double, _ groundFound: Bool) -> String {
        if spanDeg.isNaN || spanDeg < 30 { return "Check" }
        if spanDeg >= 60 && !rmsCm.isNaN && rmsCm <= 1.0 && groundFound { return "Good" }
        return "OK"
    }

    static func == (a: TreeRecord, b: TreeRecord) -> Bool {
        a.log == b.log && a.note == b.note && a.species == b.species
            && (a.tapeCm == b.tapeCm || (a.tapeCm.isNaN && b.tapeCm.isNaN))
    }
}

/// Saved trees, in the app's Documents/trees folder (also in the Files app, On My iPhone, TreeScan): one line per tree
/// in trees.csv, one photo, one log of every analysed frame (JSON lines), and a capture folder in the layout of Orb's
/// datasets (Trees.json + tree_<time>_view_<n>.jpg) so the project's scripts can read our own real trees. The same
/// files and columns as the Android app's TreeStore, so apps/android/tools/field_test.py reads both phones.
/// Nothing leaves the phone unless shared.
final class TreeStore {
    static let header = "time,dbh_cm,fit_rms_cm,distance_m,places,span_deg,quick_dbh_cm,lat,lon,species,tape_cm,"
        + "breast_height_m,ground_found,quality,note,photo,log,capture"

    let dir: URL
    private let fm = FileManager.default
    private let lock = NSRecursiveLock()

    var csv: URL { dir.appendingPathComponent("trees.csv") }

    init(dir: URL? = nil) {
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        self.dir = dir ?? documents.appendingPathComponent("trees", isDirectory: true)
        try? fm.createDirectory(at: self.dir, withIntermediateDirectories: true)
        // a trees.csv from an older version: its trees are carried over to the new columns (read by name), and the old
        // file is kept as a copy
        if let first = (try? String(contentsOf: csv, encoding: .utf8))?.components(separatedBy: "\n").first,
           first != Self.header {
            let old = self.dir.appendingPathComponent("trees_old_\(Int(Date().timeIntervalSince1970 * 1000)).csv")
            try? fm.copyItem(at: csv, to: old)
            try? rewrite(Array(parse(old).reversed()))
        }
    }

    /// Saves one tree. `photos` are the capture photos in the order they were taken (up to 7); `centre` is the fitted
    /// trunk centre (x, z) and `groundY` the ground height (NaN: not found), in ARKit's world (metres, y up).
    @discardableResult
    func save(_ r: TreeRecord, photo: Data?, log: [String], photos: [KeyFrame], centre: [Double]?, radiusM: Double,
              groundY: Double) throws -> TreeRecord {
        lock.lock()
        defer { lock.unlock() }
        let now = Date()
        let stamp = Self.format(now, "yyyyMMdd_HHmmss_SSS")  // two saves in a second differ
        let photoName = photo != nil ? "tree_\(stamp).jpg" : ""
        if let photo { try photo.write(to: dir.appendingPathComponent(photoName), options: .atomic) }
        let logName = "tree_\(stamp).jsonl"
        try (log.joined(separator: "\n") + "\n").write(to: dir.appendingPathComponent(logName), atomically: true,
                                                       encoding: .utf8)
        let captureName = photos.isEmpty ? "" : "capture_\(stamp)"
        var clean = r
        clean.note = Self.safe(r.note)
        clean.species = Self.safe(r.species)
        if !photos.isEmpty {
            try writeCapture(dir.appendingPathComponent(captureName, isDirectory: true), tree: "tree_\(stamp)",
                             photos: photos, centre: centre, radiusM: radiusM, groundY: groundY, r: clean)
        }
        var rec = clean
        rec.time = Self.format(now, "yyyy-MM-dd HH:mm:ss")
        rec.photo = photoName
        rec.log = logName
        rec.capture = captureName
        if !fm.fileExists(atPath: csv.path) {
            try (Self.header + "\n").write(to: csv, atomically: true, encoding: .utf8)
        }
        let handle = try FileHandle(forWritingTo: csv)
        defer { try? handle.close() }
        try handle.seekToEnd()
        try handle.write(contentsOf: Data((Self.line(rec) + "\n").utf8))
        return rec
    }

    /// Changes the note, species and tape value of a saved tree (in trees.csv and its Trees.json).
    func update(_ id: String, note: String, species: String, tapeCm: Double) throws {
        lock.lock()
        defer { lock.unlock() }
        let trees = all().reversed().map { t -> TreeRecord in
            guard t.log == id else { return t }
            var u = t
            u.note = Self.safe(note)
            u.species = Self.safe(species)
            u.tapeCm = tapeCm
            return u
        }
        try rewrite(Array(trees))
        guard let t = trees.first(where: { $0.log == id }), !t.capture.isEmpty else { return }
        let f = dir.appendingPathComponent(t.capture).appendingPathComponent("Trees.json")
        guard let data = try? Data(contentsOf: f),
              var root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              var elements = root["Elements"] as? [[String: Any]], !elements.isEmpty else { return }
        elements[0]["Note"] = t.note
        elements[0]["Species"] = t.species
        elements[0]["TapeDBHcm"] = t.tapeCm.isNaN ? nil : t.tapeCm
        root["Elements"] = elements
        try Self.json(root).write(to: f, options: .atomic)
    }

    /// Deletes a saved tree: its line in trees.csv, its photo, log and capture folder.
    func delete(_ id: String) throws {
        lock.lock()
        defer { lock.unlock() }
        let trees = Array(all().reversed())
        guard let gone = trees.first(where: { $0.log == id }) else { return }
        try rewrite(trees.filter { $0.log != id })
        for name in [gone.photo, gone.log, gone.capture] where !name.isEmpty {
            try? fm.removeItem(at: dir.appendingPathComponent(name))
        }
    }

    private func rewrite(_ trees: [TreeRecord]) throws {
        let text = Self.header + "\n" + trees.map { Self.line($0) + "\n" }.joined()
        try text.write(to: csv, atomically: true, encoding: .utf8)
    }

    static func line(_ t: TreeRecord) -> String {
        [t.time, fmt(t.dbhCm), fmt(t.fitRmsCm), fmt(t.distanceM, 3), String(t.places), fmt(t.spanDeg, 0),
         fmt(t.quickDbhCm), t.lat.map { fmt($0, 6) } ?? "", t.lon.map { fmt($0, 6) } ?? "", t.species, fmt(t.tapeCm),
         fmt(t.breastHeightM), t.groundFound ? "1" : "0", t.quality, t.note, t.photo, t.log, t.capture]
            .joined(separator: ",")
    }

    /// Trees.json in Orb's layout (one element, the same field names as Orb's Views), with the photos as the camera
    /// stores them. Camera convention (ARKit, the same as ARCore's, written into the file): the quaternion turns the
    /// camera into the world; the camera looks along its -Z, image x (to the right) is +X, image y (down) is -Y;
    /// world y is up, metres.
    private func writeCapture(_ folder: URL, tree: String, photos: [KeyFrame], centre: [Double]?, radiusM: Double,
                              groundY: Double, r: TreeRecord) throws {
        let images = folder.appendingPathComponent("images", isDirectory: true)
        try fm.createDirectory(at: images, withIntermediateDirectories: true)
        var views: [[String: Any]] = []
        for (i, s) in photos.enumerated() {
            let name = "\(tree)_view_\(i).jpg"
            try s.jpeg.write(to: images.appendingPathComponent(name), options: .atomic)
            views.append([
                "Image": "images/\(name)",
                "CameraLocation": Self.xyz(Double(s.position[0]), Double(s.position[1]), Double(s.position[2])),
                "RotationQuaternionW": Double(s.rotation[3]), "RotationQuaternionX": Double(s.rotation[0]),
                "RotationQuaternionY": Double(s.rotation[1]), "RotationQuaternionZ": Double(s.rotation[2]),
                "fx": Double(s.lens.fx), "fy": Double(s.lens.fy), "cx": Double(s.lens.cx), "cy": Double(s.lens.cy),
                "ImageWidth": s.width, "ImageHeight": s.height,
                "TimestampNs": Int64(s.timestamp * 1e9),
            ])
        }
        var element: [String: Any] = [
            "Name": tree, "Species": r.species, "Note": r.note, "AppDBHcm": r.dbhCm, "BreastHeightM": r.breastHeightM,
            "Views": views,
        ]
        if !r.tapeCm.isNaN { element["TapeDBHcm"] = r.tapeCm }
        if !r.quickDbhCm.isNaN { element["QuickDBHcm"] = r.quickDbhCm }
        if let centre, !radiusM.isNaN {
            var circle: [String: Any] = ["CentreX": centre[0], "CentreZ": centre[1], "Radius": radiusM]
            // the height of the circle is only known when ARKit found the ground
            if !groundY.isNaN { circle["Centre"] = Self.xyz(centre[0], groundY + r.breastHeightM, centre[1]) }
            element["AppCircle"] = circle
        }
        if !groundY.isNaN { element["GroundY"] = groundY }
        let root: [String: Any] = [
            "Convention": "ARKit camera pose (the same convention as ARCore's): quaternion camera-to-world; camera looks "
                + "along -Z, image x = +X, image y = -Y; world Y up; metres; photos stored as the camera gives them "
                + "(sideways for an upright phone)",
            "Elements": [element],
        ]
        try Self.json(root).write(to: folder.appendingPathComponent("Trees.json"), options: .atomic)
    }

    func all() -> [TreeRecord] {
        lock.lock()
        defer { lock.unlock() }
        return parse(csv)
    }

    /// The trees of a trees.csv, newest first; columns are found by name, so older files read too.
    private func parse(_ file: URL) -> [TreeRecord] {
        guard let text = try? String(contentsOf: file, encoding: .utf8) else { return [] }
        let lines = text.components(separatedBy: "\n")
        guard let first = lines.first, !first.isEmpty else { return [] }
        var cols: [String: Int] = [:]
        for (i, name) in first.components(separatedBy: ",").enumerated() { cols[name] = i }
        var out: [TreeRecord] = []
        for line in lines.dropFirst() where !line.trimmingCharacters(in: .whitespaces).isEmpty {
            let p = line.components(separatedBy: ",")
            if p.count < cols.count { continue }
            func t(_ k: String) -> String { cols[k].map { p[$0] } ?? "" }  // a column an older file lacks reads as empty
            func d(_ k: String) -> Double { Double(t(k)) ?? Double.nan }
            out.append(TreeRecord(
                time: t("time"), dbhCm: d("dbh_cm"), fitRmsCm: d("fit_rms_cm"), distanceM: d("distance_m"),
                places: Int(t("places")) ?? 0, spanDeg: d("span_deg"), quickDbhCm: d("quick_dbh_cm"),
                lat: Double(t("lat")), lon: Double(t("lon")), note: t("note"), photo: t("photo"), log: t("log"),
                capture: t("capture"), species: t("species"), tapeCm: d("tape_cm"),
                breastHeightM: Double(t("breast_height_m")) ?? 1.3, groundFound: t("ground_found") == "1"))
        }
        return out.reversed()
    }

    func photoURL(_ name: String) -> URL? {
        guard !name.isEmpty else { return nil }
        let u = dir.appendingPathComponent(name)
        return fm.fileExists(atPath: u.path) ? u : nil
    }

    /// The capture photos of a tree, in the order they were taken.
    func capturePhotos(_ t: TreeRecord) -> [URL] {
        guard !t.capture.isEmpty else { return [] }
        let images = dir.appendingPathComponent(t.capture).appendingPathComponent("images")
        let files = (try? fm.contentsOfDirectory(at: images, includingPropertiesForKeys: nil)) ?? []
        func index(_ u: URL) -> Int {
            let name = u.deletingPathExtension().lastPathComponent
            return Int(name.components(separatedBy: "_view_").last ?? "") ?? 0
        }
        return files.filter { $0.pathExtension == "jpg" }.sorted { index($0) < index($1) }
    }

    /// trees.csv to share (nil if no tree is saved yet).
    var csvToShare: URL? { fm.fileExists(atPath: csv.path) && !all().isEmpty ? csv : nil }

    /// Everything in one zip (trees.csv, photos, frame logs and the capture folders in Orb's layout), or only one tree
    /// when `only` is given. Made in the temporary folder, shared with the share sheet.
    func exportZip(only: TreeRecord? = nil) throws -> URL? {
        lock.lock()
        defer { lock.unlock() }
        let trees = all()
        if trees.isEmpty { return nil }
        let tmp = fm.temporaryDirectory
        let stamp = Self.format(Date(), "yyyyMMdd_HHmm")
        let name = only == nil ? "treescan_all_\(stamp)" : "treescan_\(only!.log.replacingOccurrences(of: ".jsonl", with: ""))"
        // a folder with what goes in, then zipped by the system (NSFileCoordinator makes a .zip of a folder)
        let folder = tmp.appendingPathComponent(name, isDirectory: true)
        try? fm.removeItem(at: folder)
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        let pick = only == nil ? trees : trees.filter { $0.log == only!.log }
        if let only {
            try (Self.header + "\n" + Self.line(only) + "\n").write(to: folder.appendingPathComponent("tree.csv"),
                                                                    atomically: true, encoding: .utf8)
        } else {
            try fm.copyItem(at: csv, to: folder.appendingPathComponent("trees.csv"))
        }
        for t in pick {
            for item in [t.photo, t.log, t.capture] where !item.isEmpty {
                let src = dir.appendingPathComponent(item)
                if fm.fileExists(atPath: src.path) { try fm.copyItem(at: src, to: folder.appendingPathComponent(item)) }
            }
        }
        let zip = tmp.appendingPathComponent(name + ".zip")
        var coordinatorError: NSError?
        var copyError: Error?
        NSFileCoordinator().coordinate(readingItemAt: folder, options: [.forUploading], error: &coordinatorError) { zipped in
            do {
                try? self.fm.removeItem(at: zip)
                try self.fm.copyItem(at: zipped, to: zip)
            } catch {
                copyError = error
            }
        }
        try? fm.removeItem(at: folder)
        if let coordinatorError { throw coordinatorError }
        if let copyError { throw copyError }
        return zip
    }

    // MARK: - Helpers (the same as the Android TreeStore's)

    private static func fmt(_ x: Double, _ digits: Int = 2) -> String {
        x.isNaN ? "" : String(format: "%.\(digits)f", x)
    }

    private static func format(_ date: Date, _ pattern: String) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = pattern
        return f.string(from: date)
    }

    private static func json(_ object: Any) throws -> Data {
        try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
    }

    /// Orb's position format: "X=... Y=... Z=..."
    static func xyz(_ x: Double, _ y: Double, _ z: Double) -> String {
        String(format: "X=%.5f Y=%.5f Z=%.5f", x, y, z)
    }

    /// The tape value written in the note ("tape 23.5", cm), if any.
    static func tapeCm(_ note: String) -> Double? {
        guard let re = try? NSRegularExpression(pattern: "tape\\s*([0-9]+(?:[.,][0-9]+)?)", options: .caseInsensitive),
              let m = re.firstMatch(in: note, range: NSRange(note.startIndex..., in: note)),
              let r = Range(m.range(at: 1), in: note) else { return nil }
        return Double(note[r].replacingOccurrences(of: ",", with: "."))
    }

    /// A number typed by the user ("23,5" or "23.5"); NaN if empty or not a number.
    static func parseNumber(_ s: String) -> Double {
        Double(s.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: ",", with: ".")) ?? Double.nan
    }

    /// One CSV field: no commas or line breaks, and no leading = + - @ (spreadsheets would run it as a formula).
    static func safe(_ n: String) -> String {
        let t = n.replacingOccurrences(of: ",", with: ";").replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "\n", with: " ").trimmingCharacters(in: .whitespaces)
        if let first = t.first, "=+-@".contains(first) { return "'" + t }
        return t
    }
}
