import ARKit
import SwiftUI
import UIKit

struct ARViewContainer: UIViewRepresentable {
    let engine: MeasureEngine

    func makeUIView(context: Context) -> ARSCNView {
        engine.sceneView
    }

    func updateUIView(_ view: ARSCNView, context: Context) {}
}

/// The measuring screen: the camera with what the model sees drawn over it, the guide (ground, trunk, walk, save),
/// the DBH from the walk-around circle and how far around the trunk you have walked. The iPhone version of
/// MeasureScreen in the Android app (TreeDBH 2.0).
struct MeasureView: View {
    @ObservedObject var engine: MeasureEngine
    let store: TreeStore
    @EnvironmentObject private var settings: AppSettings
    @EnvironmentObject private var location: LocationManager

    @State private var showTrees = false
    @State private var showHelp = false
    @State private var showSettings = false
    @State private var showSave = false
    @State private var errorText: String?

    private var state: MeasureState { engine.state }
    static let green = Color(red: 0, green: 0.9, blue: 0.46)
    static let yellow = Color(red: 1, green: 0.84, blue: 0)

    var body: some View {
        ZStack {
            ARViewContainer(engine: engine)
                .ignoresSafeArea()
            Overlay(state: state)
                .ignoresSafeArea()
            VStack(spacing: 8) {
                topPanel
                Spacer()
                if let map = state.walkMap, !state.walkRadius.isNaN {
                    HStack {
                        WalkMap(places: map, radius: state.walkRadius)
                        Spacer()
                    }
                }
                if !engine.thumbs.isEmpty {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(Array(engine.thumbs.enumerated()), id: \.offset) { _, image in
                                Image(uiImage: image)
                                    .resizable()
                                    .scaledToFill()
                                    .frame(width: 52, height: 70)
                                    .clipShape(RoundedRectangle(cornerRadius: 6))
                            }
                        }
                    }
                }
                bottomBar
            }
            .padding(12)
        }
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true  // no sleep while measuring
            location.start()
            engine.start()
        }
        .sheet(isPresented: $showTrees, onDismiss: { engine.paused = false }) {
            TreesView(store: store, engine: engine)
                .environmentObject(settings)
        }
        .sheet(isPresented: $showHelp, onDismiss: { engine.paused = false }) {
            HelpView()
        }
        .sheet(isPresented: $showSettings, onDismiss: { engine.paused = false }) {
            SettingsView()
                .environmentObject(settings)
        }
        .sheet(isPresented: $showSave, onDismiss: {
            engine.dialogOpen = false
            engine.dialogFit = nil
        }) {
            SaveTreeView(dbhCm: 200 * (engine.dialogFit?.r ?? state.dbhCm / 200)) { tape, species, note in
                engine.saveTree(note: note, species: species, tapeCm: tape)
            }
        }
        .alert("Something went wrong", isPresented: Binding(get: { errorText != nil }, set: { if !$0 { errorText = nil } })) {
            Button("OK", role: .cancel) { errorText = nil }
        } message: {
            Text(errorText ?? "")
        }
    }

    // MARK: - Panels

    private var topPanel: some View {
        VStack(alignment: .leading, spacing: 6) {
            // the guide: ground, trunk, walk, save
            let trunk = state.reading?.ok == true || state.walkViews > 0
            let span = state.walkSpanDeg
            HStack(spacing: 6) {
                Step(label: "Ground", done: state.groundFound, now: !state.groundFound)
                Step(label: "Trunk", done: trunk, now: state.groundFound && !trunk)
                Step(label: String(format: "Walk %.0f°", span), done: span >= settings.targetSpan,
                     now: trunk && span < settings.targetSpan)
                Step(label: "Save", done: false, now: state.locked)
            }
            Text(engine.modelProblem ?? state.status)
                .font(.callout)
                .foregroundStyle(.white)
                .fixedSize(horizontal: false, vertical: true)
            Text(dbhText)
                .font(.system(size: 30, weight: .semibold, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(state.locked ? Self.green : Color.white)
            progressBar
            Text(detailText)
                .font(.footnote)
                .foregroundStyle(Color.white.opacity(0.85))
            if !engine.notice.isEmpty {
                Text(engine.notice)
                    .font(.footnote.weight(.semibold))
                    .foregroundStyle(Self.green)
                    .task(id: engine.notice) {
                        try? await Task.sleep(nanoseconds: 5_000_000_000)
                        engine.notice = ""
                    }
            }
            HStack(spacing: 16) {
                Button("Help") { engine.paused = true; showHelp = true }
                Button("Settings") { engine.paused = true; showSettings = true }
            }
            .font(.footnote)
            .tint(Color(red: 0.73, green: 0.87, blue: 0.98))
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.black.opacity(0.62), in: RoundedRectangle(cornerRadius: 12))
        .environment(\.colorScheme, .dark)
    }

    /// How far around the trunk: the bar is full at the target, the white mark at 30 degrees is the least for a DBH.
    private var progressBar: some View {
        let full = max(settings.targetSpan, 60.0)
        let s = state.walkSpanDeg
        let colour: Color = s >= settings.targetSpan ? Self.green
            : (s >= MeasureTracker.minSpanDeg ? Self.yellow : Color(red: 1, green: 0.54, blue: 0.4))
        return GeometryReader { g in
            ZStack(alignment: .leading) {
                Capsule().fill(Color.white.opacity(0.33))
                Capsule().fill(colour).frame(width: g.size.width * CGFloat(min(max(s / full, 0), 1)))
                Rectangle().fill(Color.white).frame(width: 2)
                    .offset(x: g.size.width * CGFloat(MeasureTracker.minSpanDeg / full) - 1)
            }
        }
        .frame(height: 10)
    }

    private var bottomBar: some View {
        HStack(spacing: 8) {
            barButton("Trees", systemImage: "list.bullet") {
                engine.paused = true
                showTrees = true
            }
            Button {
                engine.dialogFit = state.lastGoodFit
                engine.dialogOpen = true
                showSave = true
            } label: {
                Text(state.locked ? "Save tree" : "Save anyway")
                    .font(.subheadline.weight(.semibold))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 12)
                    .frame(maxWidth: .infinity)
                    .background(saveEnabled ? (state.locked ? Self.green : Color.accentColor) : Color.gray.opacity(0.7),
                                in: Capsule())
                    .foregroundStyle(.white)
            }
            .disabled(!saveEnabled)
            barButton("New tree", systemImage: "arrow.counterclockwise") {
                engine.resetMeasurement()
                engine.notice = ""
            }
        }
    }

    private var saveEnabled: Bool { !state.dbhCm.isNaN && !engine.saving }

    private func barButton(_ title: String, systemImage: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 2) {
                Image(systemName: systemImage)
                Text(title).font(.caption2)
            }
            .frame(minWidth: 64)
            .padding(.vertical, 8)
            .background(Color.white.opacity(0.85), in: RoundedRectangle(cornerRadius: 12))
            .foregroundStyle(.black)
        }
    }

    private var dbhText: String {
        if state.dbhCm.isNaN { return "DBH  --" }
        let spread = state.spreadCm.isNaN ? "" : String(format: "  ± %.1f", state.spreadCm)
        return String(format: "DBH  %.1f cm", state.dbhCm) + spread
    }

    private var detailText: String {
        var text = String(format: "Around the trunk %.0f° of %.0f    %d places    %d photos caught",
                          state.walkSpanDeg, settings.targetSpan, state.walkViews, state.keyframes)
        text += "\n" + (state.distanceM.isNaN ? "Distance  --" : String(format: "Distance  %.2f m", state.distanceM))
        text += "    model \(state.modelMs) ms"
        text += state.groundFound ? String(format: "\nBreast height: %.2f m above the ground", settings.breastHeight)
                                  : "\nBreast height: photo centre until the ground is found"
        return text
    }

    static func cm(_ x: Double) -> String {
        x.isNaN ? "--" : String(format: "%.1f cm", x)
    }
}

/// One step of the guide at the top: done (green), now (yellow) or still to come (grey).
struct Step: View {
    let label: String
    let done: Bool
    let now: Bool

    var body: some View {
        let c: Color = done ? MeasureView.green : (now ? MeasureView.yellow : Color.gray)
        Text((done ? "✓ " : "") + label)
            .font(.caption)
            .foregroundStyle(c)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(c.opacity(0.22), in: RoundedRectangle(cornerRadius: 10))
    }
}

/// Drawn over the camera: the aiming cross, the strip the model reads (white box), the trunk pixels it found (blue
/// dots) and the trunk edges at breast height (red: problem, yellow: measuring, green: done).
struct Overlay: View {
    let state: MeasureState

    var body: some View {
        Canvas { context, size in
            // aiming cross: the trunk goes through it, at chest height
            let c = CGPoint(x: size.width / 2, y: size.height / 2)
            var cross = Path()
            cross.move(to: CGPoint(x: c.x - 16, y: c.y))
            cross.addLine(to: CGPoint(x: c.x + 16, y: c.y))
            cross.move(to: CGPoint(x: c.x, y: c.y - 16))
            cross.addLine(to: CGPoint(x: c.x, y: c.y + 16))
            context.stroke(cross, with: .color(Color.white.opacity(0.8)), lineWidth: 1.5)

            guard let r = state.reading else { return }
            var dots = Path()
            for p in r.maskPoints {
                dots.addEllipse(in: CGRect(x: p.x - 1.5, y: p.y - 1.5, width: 3, height: 3))
            }
            context.fill(dots, with: .color(Color(red: 0, green: 0.9, blue: 1).opacity(0.33)))
            if r.strip.count == 4 {
                var box = Path()
                box.move(to: r.strip[0])
                for p in r.strip.dropFirst() { box.addLine(to: p) }
                box.closeSubpath()
                context.stroke(box, with: .color(Color.white.opacity(0.4)), lineWidth: 1.5)
            }
            if r.edges.count == 2 {
                let colour: Color = state.locked ? MeasureView.green : (r.ok ? MeasureView.yellow : .red)
                var line = Path()
                line.move(to: r.edges[0])
                line.addLine(to: r.edges[1])
                context.stroke(line, with: .color(colour), lineWidth: 2.5)
                for p in r.edges {
                    context.fill(Path(ellipseIn: CGRect(x: p.x - 5, y: p.y - 5, width: 10, height: 10)), with: .color(colour))
                }
            }
        }
        .allowsHitTesting(false)
    }
}

/// Walk-around, seen from above: the fitted trunk (green circle) and where the phone was (dots), 1.5 m across.
struct WalkMap: View {
    let places: [CGPoint]
    let radius: Double

    var body: some View {
        Canvas { context, size in
            let mid = CGPoint(x: size.width / 2, y: size.height / 2)
            let perMetre = size.width / 1.5
            let r = max(CGFloat(radius) * perMetre, 1.5)
            context.stroke(Path(ellipseIn: CGRect(x: mid.x - r, y: mid.y - r, width: 2 * r, height: 2 * r)),
                           with: .color(MeasureView.green), lineWidth: 1.5)
            var dots = Path()
            for p in places {
                let x = mid.x + p.x * perMetre
                let y = mid.y + p.y * perMetre
                if x >= 0 && x <= size.width && y >= 0 && y <= size.height {
                    dots.addEllipse(in: CGRect(x: x - 2, y: y - 2, width: 4, height: 4))
                }
            }
            context.fill(dots, with: .color(.white))
        }
        .frame(width: 130, height: 130)
        .background(Color.black.opacity(0.62), in: RoundedRectangle(cornerRadius: 8))
        .allowsHitTesting(false)
    }
}

/// Asked when Save is tapped: the tape value (optional), the species and a note.
struct SaveTreeView: View {
    @Environment(\.dismiss) private var dismiss

    let dbhCm: Double
    let onSave: (Double, String, String) -> Bool   // false: nothing to save any more (tracking lost)

    @State private var tape = ""
    @State private var tapeIsAround = false
    @State private var species = ""
    @State private var note = ""
    @State private var problem: String?

    var body: some View {
        NavigationStack {
            Form {
                TapeField(tape: $tape, around: $tapeIsAround)
                Section("Species") {
                    SpeciesPicker(value: $species)
                }
                Section("Note (optional)") {
                    TextField("Note", text: $note)
                }
                if let problem {
                    Section { Text(problem).foregroundStyle(.red) }
                }
            }
            .navigationTitle(dbhCm.isNaN ? "Save tree" : String(format: "Save tree: %.1f cm", dbhCm))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") { save() }
                }
            }
        }
    }

    private func save() {
        let value = TreeStore.parseNumber(tape)
        if !tape.trimmingCharacters(in: .whitespaces).isEmpty && (value.isNaN || value <= 0) {
            problem = "The tape value is not a number"
            return
        }
        let dbh = tapeIsAround ? value / Double.pi : value
        if onSave(dbh, species, note) {
            dismiss()
        } else {
            problem = "The measurement was reset (tracking lost): walk again, then save"
        }
    }
}

/// The tape value: DBH in cm, or what a normal tape shows around the trunk (turned into the DBH).
struct TapeField: View {
    @Binding var tape: String
    @Binding var around: Bool

    var body: some View {
        Section {
            Picker("Tape shows", selection: $around) {
                Text("Diameter (DBH)").tag(false)
                Text("Around (circumference)").tag(true)
            }
            .pickerStyle(.segmented)
            HStack {
                TextField(around ? "Around the trunk" : "Tape DBH", text: $tape)
                    .keyboardType(.decimalPad)
                Text("cm").foregroundStyle(.secondary)
            }
            let v = TreeStore.parseNumber(tape)
            if around, !v.isNaN, v > 0 {
                Text(String(format: "DBH %.1f cm", v / Double.pi)).foregroundStyle(.secondary)
            }
        } header: {
            Text("Tape at breast height (optional)")
        } footer: {
            Text("Saved as the tape DBH in trees.csv (tape_cm) and in Trees.json (TapeDBHcm).")
        }
    }
}

/// Quick buttons for the common Icelandic trees, plus free text.
struct SpeciesPicker: View {
    @Binding var value: String
    static let common = ["Birch", "Spruce", "Pine", "Larch", "Rowan", "Willow", "Aspen"]

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 72), spacing: 6)], spacing: 6) {
                ForEach(Self.common, id: \.self) { sp in
                    let on = value.caseInsensitiveCompare(sp) == .orderedSame
                    Button(sp) { value = on ? "" : sp }
                        .font(.caption)
                        .buttonStyle(.bordered)
                        .tint(on ? .accentColor : .gray)
                }
            }
            TextField("Other species", text: $value)
        }
    }
}

struct SettingsView: View {
    @EnvironmentObject private var settings: AppSettings
    @Environment(\.dismiss) private var dismiss

    @State private var breast = 1.3
    @State private var target = 60.0
    @State private var auto = false
    @State private var vibrate = true

    var body: some View {
        NavigationStack {
            Form {
                Section("Breast height above the ground") {
                    Picker("Breast height", selection: $breast) {
                        Text("1.30 m (Europe)").tag(1.3)
                        Text("1.37 m (USA)").tag(1.37)
                    }
                    .pickerStyle(.segmented)
                }
                Section("Walk around the trunk before it counts as done") {
                    Picker("Target", selection: $target) {
                        ForEach([45.0, 60.0, 90.0], id: \.self) { Text(String(format: "%.0f°", $0)).tag($0) }
                    }
                    .pickerStyle(.segmented)
                }
                Section {
                    Toggle("Auto-save when the walk is done and the fit is good", isOn: $auto)
                    Toggle("Buzz for every photo caught", isOn: $vibrate)
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        settings.breastHeight = breast
                        settings.targetSpan = target
                        settings.autoSave = auto
                        settings.vibrate = vibrate
                        settings.store()
                        dismiss()
                    }
                }
            }
            .onAppear {
                breast = settings.breastHeight
                target = settings.targetSpan
                auto = settings.autoSave
                vibrate = settings.vibrate
            }
        }
    }
}

struct HelpView: View {
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                Text("""
                1. Ground: point the phone down at the ground by your feet for a moment. The app then knows where breast height is (1.3 m above the ground, see Settings).

                2. Trunk: hold the phone upright at chest height, about 1 m from the trunk, trunk through the cross. Good light helps the phone keep track of where it is.

                3. Walk: walk slowly sideways around the trunk, keeping it in the cross. The phone buzzes softly for every photo it catches. The bar fills up to the target (60 degrees, see Settings); the white mark at 30 degrees is the least for a DBH.

                4. Save: the app keeps 7 photos spread around the trunk with their camera positions, like Orb's trees, plus GPS. Add the tape value and species if you have them. Auto-save (Settings) saves by itself when the walk is long enough and the fit is good.

                No depth is used (no LiDAR): the DBH comes from the trunk edges seen from many places, as Orb asked. White box: the strip the model reads. Blue dots: trunk it found. Line: trunk edges (yellow measuring, green done, red problem). Map: where you stood and the trunk.
                """)
                .padding()
            }
            .navigationTitle("How to measure")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("OK") { dismiss() }
                }
            }
        }
    }
}
