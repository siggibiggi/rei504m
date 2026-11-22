import ImageIO
import SwiftUI
import UIKit

struct ExportFile: Identifiable {
    let id = UUID()
    let url: URL
}

/// Small copies of the saved photos, made without decoding the whole photo.
enum Thumbnails {
    /// `sideways`: a capture photo as the camera stores it, turned upright to show.
    static func load(_ url: URL?, maxPixels: Int, sideways: Bool = false) -> UIImage? {
        guard let url, let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixels,
            kCGImageSourceCreateThumbnailWithTransform: true,
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
        return UIImage(cgImage: cg, scale: 1, orientation: sideways ? .right : .up)
    }
}

func qualityColor(_ q: String) -> Color {
    switch q {
    case "Good": return Color(red: 0.18, green: 0.49, blue: 0.2)
    case "OK": return Color(red: 0.98, green: 0.66, blue: 0.15)
    default: return Color(red: 0.78, green: 0.16, blue: 0.16)
    }
}

struct QualityBadge: View {
    let quality: String

    var body: some View {
        Text(quality)
            .font(.caption.weight(.semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, 8)
            .padding(.vertical, 2)
            .background(qualityColor(quality), in: RoundedRectangle(cornerRadius: 8))
    }
}

/// The saved trees, newest first: CSV shares trees.csv (the same columns as the Android app), Export all shares one
/// zip with everything. Tap a tree to see its photos, edit or delete it.
struct TreesView: View {
    let store: TreeStore
    let engine: MeasureEngine
    @Environment(\.dismiss) private var dismiss

    @State private var trees: [TreeRecord] = []
    @State private var exportFile: ExportFile?
    @State private var errorText: String?

    var body: some View {
        NavigationStack {
            List {
                Section {
                    NavigationLink {
                        OrbTestView(engine: engine)
                    } label: {
                        Label("Test on Orb's real trees (Haukadalur)", systemImage: "checkmark.seal")
                    }
                }
                Section {
                    if trees.isEmpty {
                        Text("No trees saved yet.").foregroundStyle(.secondary)
                    }
                    ForEach(trees) { t in
                        NavigationLink {
                            TreeDetailView(store: store, tree: t, onChange: reload)
                        } label: {
                            TreeRow(tree: t, photo: store.photoURL(t.photo))
                        }
                    }
                } header: {
                    let good = trees.filter { $0.quality == "Good" }.count
                    Text("\(trees.count) trees saved" + (trees.isEmpty ? "" : "   (\(good) good)"))
                } footer: {
                    Text("Tap a tree to see its photos, edit or delete it. The files are also in the Files app: "
                         + "On My iPhone, TreeScan, trees.")
                }
            }
            .navigationTitle("Trees")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button("Back") { dismiss() }
                }
                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button("CSV") {
                        if let url = store.csvToShare { exportFile = ExportFile(url: url) } else { errorText = "No trees saved yet" }
                    }
                    Button("Export all") { exportAll() }
                }
            }
            .sheet(item: $exportFile) { file in
                ShareSheet(items: [file.url])
            }
            .alert("TreeScan", isPresented: Binding(get: { errorText != nil }, set: { if !$0 { errorText = nil } })) {
                Button("OK", role: .cancel) { errorText = nil }
            } message: {
                Text(errorText ?? "")
            }
            .onAppear(perform: reload)
        }
    }

    private func reload() {
        trees = store.all()
    }

    private func exportAll() {
        do {
            if let url = try store.exportZip() { exportFile = ExportFile(url: url) } else { errorText = "Nothing to export" }
        } catch {
            errorText = error.localizedDescription
        }
    }
}

struct TreeRow: View {
    let tree: TreeRecord
    let photo: URL?
    @State private var image: UIImage?

    var body: some View {
        HStack(spacing: 12) {
            Group {
                if let image {
                    Image(uiImage: image).resizable().scaledToFill()
                } else {
                    Color.gray.opacity(0.2)
                }
            }
            .frame(width: 54, height: 72)
            .clipShape(RoundedRectangle(cornerRadius: 6))
            VStack(alignment: .leading, spacing: 2) {
                Text(String(format: "DBH %.1f cm", tree.dbhCm)
                     + (tree.tapeCm.isNaN ? "" : String(format: "   tape %.1f", tree.tapeCm)))
                    .font(.headline)
                Text((tree.species.isEmpty ? "species not set" : tree.species) + "   " + tree.time)
                    .font(.caption)
                Text(String(format: "%.0f° around, %d places", tree.spanDeg, tree.places))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
            QualityBadge(quality: tree.quality)
        }
        .task(id: tree.photo) {
            let url = photo
            image = await Task.detached { Thumbnails.load(url, maxPixels: 200) }.value
        }
    }
}

/// One saved tree: its numbers, the 7 photos around the trunk, the tape value, species and note to change, share or
/// delete.
struct TreeDetailView: View {
    let store: TreeStore
    let onChange: () -> Void
    @Environment(\.dismiss) private var dismiss

    @State private var tree: TreeRecord
    @State private var tape: String
    @State private var tapeIsAround = false
    @State private var species: String
    @State private var note: String
    @State private var photos: [UIImage] = []
    @State private var confirmDelete = false
    @State private var exportFile: ExportFile?
    @State private var message: String?

    init(store: TreeStore, tree: TreeRecord, onChange: @escaping () -> Void) {
        self.store = store
        self.onChange = onChange
        _tree = State(initialValue: tree)
        _tape = State(initialValue: tree.tapeCm.isNaN ? "" : String(format: "%.1f", tree.tapeCm))
        _species = State(initialValue: tree.species)
        _note = State(initialValue: tree.note)
    }

    var body: some View {
        Form {
            Section {
                HStack {
                    Text(String(format: "DBH %.1f cm", tree.dbhCm)).font(.largeTitle.weight(.semibold))
                    Spacer()
                    QualityBadge(quality: tree.quality)
                }
                Text(String(format: "Walked %.0f° around the trunk, %d places, fit ± %.1f cm, distance %.2f m",
                            tree.spanDeg, tree.places, tree.fitRmsCm, tree.distanceM))
                Text(String(format: "Breast height %.2f m", tree.breastHeightM)
                     + (tree.groundFound ? " above the ground" : " (ground not found: photo centre)"))
                if let lat = tree.lat, let lon = tree.lon {
                    Text(tree.time + String(format: "   GPS %.5f, %.5f", lat, lon))
                } else {
                    Text(tree.time)
                }
                if !tree.tapeCm.isNaN {
                    Text(String(format: "App minus tape: %+.1f cm", tree.dbhCm - tree.tapeCm))
                }
            }
            .font(.footnote)
            Section {
                if photos.isEmpty {
                    Text("No photos kept for this tree.").foregroundStyle(.secondary)
                } else {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(Array(photos.enumerated()), id: \.offset) { _, image in
                                Image(uiImage: image).resizable().scaledToFit().frame(height: 160)
                            }
                        }
                    }
                }
            } header: {
                Text("\(photos.count) photos around the trunk (with their camera positions in Trees.json)")
            }
            TapeField(tape: $tape, around: $tapeIsAround)
            Section("Species") {
                SpeciesPicker(value: $species)
            }
            Section("Note") {
                TextField("Note", text: $note)
            }
            Section {
                Button("Save changes") { save() }
                Button("Delete", role: .destructive) { confirmDelete = true }
            }
            if let message {
                Section { Text(message).foregroundStyle(.secondary) }
            }
        }
        .navigationTitle(tree.time)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button("Share tree") {
                    do {
                        if let url = try store.exportZip(only: tree) { exportFile = ExportFile(url: url) }
                    } catch {
                        message = error.localizedDescription
                    }
                }
            }
        }
        .sheet(item: $exportFile) { file in
            ShareSheet(items: [file.url])
        }
        .confirmationDialog("Delete this tree?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Delete", role: .destructive) {
                do {
                    try store.delete(tree.log)
                    onChange()
                    dismiss()
                } catch {
                    message = error.localizedDescription
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Its line, photo, log and the 7 photos are removed from the phone. This cannot be undone.")
        }
        .task {
            let urls = store.capturePhotos(tree)
            photos = await Task.detached { urls.compactMap { Thumbnails.load($0, maxPixels: 640, sideways: true) } }.value
        }
    }

    private func save() {
        let value = TreeStore.parseNumber(tape)
        if !tape.trimmingCharacters(in: .whitespaces).isEmpty && (value.isNaN || value <= 0) {
            message = "The tape value is not a number"
            return
        }
        let dbh = tapeIsAround ? value / Double.pi : value
        do {
            try store.update(tree.log, note: note, species: species, tapeCm: dbh)
            tree.note = TreeStore.safe(note)
            tree.species = TreeStore.safe(species)
            tree.tapeCm = dbh
            tapeIsAround = false
            tape = dbh.isNaN ? "" : String(format: "%.1f", dbh)
            message = "Saved"
            onChange()
        } catch {
            message = error.localizedDescription
        }
    }
}

/// Runs the app's own measuring on Orb's real Haukadalur trees and compares with Orb's measured DBH.
struct OrbTestView: View {
    let engine: MeasureEngine

    @State private var results: [OrbReplay.TreeResult] = []
    @State private var progress = ""
    @State private var running = false
    @State private var root: URL? = OrbReplay.findRoot()

    var body: some View {
        List {
            Section {
                Text("The app's own model and circle fit on Orb's photos and corrected camera positions (no depth), "
                     + "compared with the DBH Orb measured.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                if root == nil {
                    Text("Orb's test photos are not in this app. Copy the orb_replay folder (the same as the Android "
                         + "app's assets/orb_replay) into TreeScan's folder: Finder, the iPhone, Files, TreeScan; or "
                         + "the Files app, On My iPhone, TreeScan.")
                        .font(.footnote)
                        .foregroundStyle(.red)
                }
                Button(results.isEmpty ? "Run the test" : "Run again") { start() }
                    .disabled(running || root == nil)
            }
            let s = OrbReplay.summary(results)
            if s.n > 0 {
                Section {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(String(format: "Median error %.2f cm", s.median))
                            .font(.title.weight(.semibold))
                        Text(String(format: "%.0f%% within 3 cm   ·   %d of %d trees measured", s.within3, s.n, results.count))
                            .font(.subheadline)
                    }
                    .foregroundStyle(.white)
                    .listRowBackground(Color(red: 0.11, green: 0.37, blue: 0.13))
                }
            }
            if !progress.isEmpty {
                Text(progress).font(.footnote).foregroundStyle(.secondary)
            }
            Section {
                ForEach(results.reversed()) { r in
                    HStack(spacing: 10) {
                        if let thumb = r.thumb {
                            Image(uiImage: thumb).resizable().scaledToFill().frame(width: 54, height: 72).clipped()
                        }
                        VStack(alignment: .leading, spacing: 2) {
                            Text(r.appCm.isNaN ? "App: no DBH" : String(format: "App %.1f cm", r.appCm)).font(.headline)
                            Text(String(format: "Orb measured %.1f cm", r.orbCm) + (r.species.isEmpty ? "" : "   \(r.species)"))
                                .font(.caption)
                            if !r.why.isEmpty {
                                Text(r.why).font(.caption2).foregroundStyle(.secondary)
                            }
                        }
                        Spacer(minLength: 0)
                        if !r.appCm.isNaN {
                            Text(String(format: "%+.1f", r.errorCm))
                                .font(.callout.weight(.semibold))
                                .foregroundStyle(.white)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(abs(r.errorCm) <= 3 ? qualityColor("Good") : qualityColor("OK"),
                                            in: RoundedRectangle(cornerRadius: 8))
                        }
                    }
                }
            }
        }
        .navigationTitle("Orb's real trees, Haukadalur")
        .navigationBarTitleDisplayMode(.inline)
        .navigationBarBackButtonHidden(running)
        .onAppear { root = OrbReplay.findRoot() }
    }

    private func start() {
        guard let root else { return }
        running = true
        results = []
        progress = ""
        engine.runOrbTest(root: root, onEach: { i, n, r in
            results.append(r)
            progress = "Tree \(i) of \(n)"
        }, onDone: { problem in
            if let problem { progress = problem }
            running = false
        })
    }
}

struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }

    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}
