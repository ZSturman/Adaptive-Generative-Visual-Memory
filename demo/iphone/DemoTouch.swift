import XCTest

/// Steps of demo/DEVICE_CHECKLIST.md that a script can do with real touches in Safari on the published demo.
final class DemoTouch: XCTestCase {
    let safari = XCUIApplication(bundleIdentifier: "com.apple.mobilesafari")
    #if targetEnvironment(simulator)
    static let simulated = true
    #else
    static let simulated = false
    #endif
    let ways = ["Soften, then remove": "blurs before", "Fade, then remove": "transparent", "Lose color, then remove": "turns gray",
                "Simplify, then remove": "round off", "All four together": "soften, fade", "Lose focus": "all of them blur",
                "Remove shapes": "one after another"]
    var web: XCUIElement { safari.webViews.firstMatch }
    var memory: XCUIElement { web.images["The memory at the chosen strength"].firstMatch }
    var slider: XCUIElement { web.sliders.firstMatch }
    var title: XCUIElement { web.staticTexts["Watch a picture be forgotten"].firstMatch }

    func text(_ part: String) -> XCUIElement { web.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", part)).firstMatch }
    func button(_ part: String) -> XCUIElement { web.buttons.matching(NSPredicate(format: "label == %@", part)).firstMatch }
    func say(_ s: String) { print("RESULT \(s)") }
    func check(_ step: String, _ ok: Bool, _ note: String) { say("\(ok ? "PASS" : "FAIL") step \(step): \(note)"); XCTAssert(ok, "step \(step): \(note)") }
    func forgotten() -> Int { Int(("\(slider.value ?? "")").prefix { $0.isNumber }) ?? -1 }
    func dBs() -> [Double] {
        web.staticTexts.matching(NSPredicate(format: "label CONTAINS ' dB'")).allElementsBoundByIndex.map(\.label).filter { $0.contains("·") }
            .compactMap { Double($0.components(separatedBy: " dB")[0].components(separatedBy: " ").last!) }
    }
    /// Bring an element to the middle part of the screen.
    func reach(_ e: XCUIElement) {
        for _ in 0..<14 {
            guard e.exists else { return }
            let y = e.frame.midY, h = safari.frame.height
            if y > h * 0.18 && y < h * 0.74 { return }
            let up = y >= h * 0.74, far = min(0.45, max(0.08, abs(y - h * 0.45) / h))
            let a = safari.coordinate(withNormalizedOffset: CGVector(dx: 0.985, dy: up ? 0.72 : 0.25))
            a.press(forDuration: 0.02, thenDragTo: a.withOffset(CGVector(dx: 0, dy: (up ? -far : far) * h)), withVelocity: 900, thenHoldForDuration: 0.15)
        }
    }
    func pop(_ label: String, _ option: String) {
        let e = web.descendants(matching: .any).matching(NSPredicate(format: "label == %@ OR label BEGINSWITH %@", label, label)).firstMatch
        reach(e); e.tap()
        let o = safari.buttons[option].firstMatch
        if !o.waitForExistence(timeout: 5) { e.tap() }
        XCTAssert(o.waitForExistence(timeout: 5), "menu option \(option)"); o.tap()
    }
    func load() -> Double {
        let t = Date()
        XCUIDevice.shared.system.open(URL(string: (ProcessInfo.processInfo.environment["DEMO_URL"] ?? "https://zsturman.github.io/Adaptive-Generative-Visual-Memory/") + "?check=\(Int(t.timeIntervalSince1970))")!)
        _ = text("Drag the strip to forget.").waitForExistence(timeout: 30)
        return Date().timeIntervalSince(t)
    }
    func settle(_ done: String, _ limit: Double) -> (String, Double) {     // wait for Python, return the status line
        let t = Date()
        while Date().timeIntervalSince(t) < limit {
            for s in [done, "could not be read", "Could not", "cannot be drawn"] where text(s).exists { return (text(s).label, Date().timeIntervalSince(t)) }
            Thread.sleep(forTimeInterval: 0.4)
        }
        return ("nothing after \(Int(limit)) s", limit)
    }
    /// How many different colors a small copy has: a blank screen has few.
    static func shades(_ i: UIImage) -> Int {
        var d = [UInt8](repeating: 0, count: 64 * 64 * 4)
        let c = CGContext(data: &d, width: 64, height: 64, bitsPerComponent: 8, bytesPerRow: 256, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        c.draw(i.cgImage!, in: CGRect(x: 0, y: 0, width: 64, height: 64))
        return Set(stride(from: 0, to: d.count, by: 4).map { Int(d[$0]) / 8 * 1024 + Int(d[$0 + 1]) / 8 * 32 + Int(d[$0 + 2]) / 8 }).count
    }
    override func setUp() { continueAfterFailure = true }

    func test1Touch() {
        let s = load(), width = safari.frame.width
        check("1", memory.exists && s < 8, String(format: "picture shown %.1f s after the address was sent, including the test's own delays", s))
        let x = title.frame
        safari.coordinate(withNormalizedOffset: CGVector(dx: 0.8, dy: 0.3)).press(forDuration: 0.03, thenDragTo: safari.coordinate(withNormalizedOffset: CGVector(dx: 0.3, dy: 0.3)))
        check("1", title.frame.minX == x.minX && memory.frame.maxX <= width, "no sideways scrolling, picture ends at \(Int(memory.frame.maxX)) of \(Int(width))")

        reach(slider)
        for (name, speed) in [("slowly", 150.0), ("fast", 2500.0)] {
            let before = forgotten(), y = title.frame.minY, p = memory.screenshot().pngRepresentation
            let from = slider.coordinate(withNormalizedOffset: CGVector(dx: name == "slowly" ? 0.02 : 0.55, dy: 0.5))
            from.press(forDuration: 0.05, thenDragTo: slider.coordinate(withNormalizedOffset: CGVector(dx: name == "slowly" ? 0.55 : 0.2, dy: 0.7)), withVelocity: XCUIGestureVelocity(speed), thenHoldForDuration: 0.1)
            let after = forgotten()
            check("2", after != before && title.frame.minY == y && memory.screenshot().pngRepresentation != p, "dragged \(name): \(before)% to \(after)%, picture followed, page moved \(title.frame.minY - y)")
        }
        reach(button("Play")); button("Play").tap(); Thread.sleep(forTimeInterval: 1)
        let playing = button("Pause").exists, a = forgotten()
        slider.coordinate(withNormalizedOffset: CGVector(dx: 0.7, dy: 0.5)).press(forDuration: 0.05, thenDragTo: slider.coordinate(withNormalizedOffset: CGVector(dx: 0.4, dy: 0.5)))
        let b = forgotten(); Thread.sleep(forTimeInterval: 1)
        check("3", playing && button("Play").exists && forgotten() == b, "played to \(a)%, stopped by a drag at \(b)%")

        for (way, words) in ways.sorted(by: { ($0.key == "Remove shapes" ? 1 : 0, $0.key) < ($1.key == "Remove shapes" ? 1 : 0, $1.key) }) {
            pop("Way of forgetting", way); let t = Date()
            let ok = text(words).waitForExistence(timeout: 20)
            check("4", ok && memory.exists, String(format: "%@ loaded in %.1f s", way, Date().timeIntervalSince(t)))
        }
        pop("Way of forgetting", "Lose focus"); _ = text("all of them blur").waitForExistence(timeout: 20)
        pop("What to show on the left", "Remove shapes"); Thread.sleep(forTimeInterval: 2)
        let match = web.switches.firstMatch.exists ? web.switches.firstMatch : web.checkBoxes.firstMatch
        reach(match); match.tap(); Thread.sleep(forTimeInterval: 1)
        let d = dBs(), leftPicture = web.images["The memory with: Remove shapes"].firstMatch
        reach(leftPicture)
        check("5", d.count == 2 && abs(d[0] - d[1]) < 0.6 && leftPicture.screenshot().pngRepresentation != memory.screenshot().pngRepresentation, "dB values \(d), pictures differ")
        check("6", title.frame.width == x.width, "page not zoomed after using the controls")
    }

    /// Where on the strip does a finger have to start? On the handle, or anywhere?
    func test5Strip() {
        _ = load(); reach(slider); Thread.sleep(forTimeInterval: 1)
        for start in [0.02, 0.08, 0.3, 0.5, 0.9] {
            var moved = 0, ends: [Int] = []
            for _ in 0..<4 {
                slider.coordinate(withNormalizedOffset: CGVector(dx: 0.005, dy: 0.5)).tap()
                let was = forgotten()
                slider.coordinate(withNormalizedOffset: CGVector(dx: start, dy: 0.5)).press(forDuration: 0.03, thenDragTo: slider.coordinate(withNormalizedOffset: CGVector(dx: 0.65, dy: 0.5)), withVelocity: 600, thenHoldForDuration: 0.05)
                ends.append(forgotten()); if ends.last! != was { moved += 1 }
            }
            check("2", moved == 4 && ends.allSatisfy { abs($0 - 65) < 7 }, "finger down at \(Int(start * 100))% of the strip, dragged to 65%: moved \(moved) of 4, ends at \(ends)")
        }
        slider.coordinate(withNormalizedOffset: CGVector(dx: 0.3, dy: 0.5)).tap()
        check("2", abs(forgotten() - 29) < 7, "a tap at 30% of the strip goes to \(forgotten())%")
        let was = forgotten(), y = title.frame.minY, from = slider.coordinate(withNormalizedOffset: CGVector(dx: 0.7, dy: 0.5))
        from.press(forDuration: 0.03, thenDragTo: from.withOffset(CGVector(dx: 0, dy: -150)), withVelocity: 600, thenHoldForDuration: 0.1)
        check("2", title.frame.minY < y - 40 && forgotten() == was, "an upward swipe that starts on the strip scrolls the page by \(Int(y - title.frame.minY)) and leaves the strength at \(forgotten())%")
    }

    func test2Python() {
        _ = load()
        XCTAssert(memory.waitForExistence(timeout: 30)); reach(memory)
        let plain = memory.screenshot().pngRepresentation
        memory.coordinate(withNormalizedOffset: CGVector(dx: 0.45, dy: 0.35)).tap()
        let one = text("selected"); let lit = memory.screenshot().pngRepresentation != plain
        check("7", one.waitForExistence(timeout: 3) && one.label.hasPrefix("One") && lit, "tap: \(one.exists ? one.label : "none")")
        let area = web.descendants(matching: .any).matching(NSPredicate(format: "label == 'Select an area'")).firstMatch
        reach(area); area.tap(); reach(memory)
        let y = title.frame.minY
        memory.coordinate(withNormalizedOffset: CGVector(dx: 0.2, dy: 0.15)).press(forDuration: 0.05, thenDragTo: memory.coordinate(withNormalizedOffset: CGVector(dx: 0.7, dy: 0.6)))
        let many = text("parts selected")
        check("7", many.waitForExistence(timeout: 3) && title.frame.minY == y, "area: \(many.exists ? many.label : "none"), page moved \(title.frame.minY - y)")

        let width = title.frame.width, name = web.textFields["Name for the selected parts"].firstMatch
        reach(name); name.tap(); name.typeText("test label")
        check("6", title.frame.width == width, "no zoom when typing")
        let add = button("Add label"); if !add.isHittable { reach(add) }; add.tap()
        Thread.sleep(forTimeInterval: 1)
        var r = settle("“test label”.", 240)
        check("8", r.0.hasPrefix("Labeled") && button("Show the parts of test label").exists, String(format: "%@ (%.0f s, first use)", r.0, r.1))

        let file = web.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH 'Choose a picture'")).firstMatch
        reach(file); file.tap()
        let lib = safari.buttons["Photo Library"].firstMatch
        XCTAssert(lib.waitForExistence(timeout: 5)); lib.tap()
        // Only photos, not screenshots. Nothing about the photo is recorded except how the page dealt with it.
        let photo = safari.images.matching(NSPredicate(format: "label BEGINSWITH 'Photo,' OR label BEGINSWITH 'Live Photo,' OR label BEGINSWITH 'HDR'")).firstMatch
        if !photo.waitForExistence(timeout: 20) { say("picker shows kinds " + Dictionary(grouping: safari.images.allElementsBoundByIndex.map { $0.label.split(separator: ",").first.map { String($0.prefix(14)) } ?? "" }, by: { $0 }).mapValues(\.count).description) }
        XCTAssert(photo.waitForExistence(timeout: 20), "no photo in the library"); photo.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap()
        for b in ["Add", "Done"] where safari.buttons[b].firstMatch.waitForExistence(timeout: 1) { safari.buttons[b].firstMatch.tap(); break }
        Thread.sleep(forTimeInterval: 2)
        r = settle("Drag the strip to forget.", 240)
        let size = web.staticTexts.matching(NSPredicate(format: "label MATCHES '[0-9]+ × [0-9]+'")).firstMatch
        check("10", r.0.hasPrefix("Drag") && title.exists, String(format: "library photo in %.0f s, shown as %@", r.1 + 2, size.exists ? size.label : "?"))
        for way in ["Fade, then remove", "Simplify, then remove", "Lose focus"] {
            pop("Way of forgetting", way); let t = Date()
            let ok = text(ways[way]!).waitForExistence(timeout: 90), took = Date().timeIntervalSince(t)
            check("11", ok && took < 30, String(format: "%@ on the library photo in %.1f s", way, took))
        }
        slider.exists ? reach(slider) : ()
        slider.coordinate(withNormalizedOffset: CGVector(dx: 0.02, dy: 0.5)).press(forDuration: 0.05, thenDragTo: slider.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)))
        let at = forgotten()
        say("slider \(slider.frame) value \(slider.value ?? "") memory \(memory.frame) sliders \(web.sliders.count)")
        if at <= 0 { let shot = XCTAttachment(screenshot: safari.screenshot()); shot.name = "strip"; shot.lifetime = .keepAlways; self.add(shot) }
        XCUIDevice.shared.orientation = .landscapeLeft; Thread.sleep(forTimeInterval: 2)
        let wide = safari.frame.width > safari.frame.height, fits = memory.frame.maxX <= safari.frame.width
        XCUIDevice.shared.orientation = .portrait; Thread.sleep(forTimeInterval: 2)
        check("12", wide && fits && forgotten() == at, "turned and back, still at \(at)%")
        XCUIDevice.shared.press(.home); Thread.sleep(forTimeInterval: 62); safari.activate(); Thread.sleep(forTimeInterval: 1)
        let back = forgotten(), kept = back == at && size.exists
        say("after a minute: \(back)%, size \(size.exists ? size.label : "?"), slider \(slider.frame), status \(text("Drag the strip to forget.").exists), label kept \(button("Show the parts of helmet").exists)")
        reach(slider)          // turning can leave it under Safari's address bar
        slider.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).press(forDuration: 0.05, thenDragTo: slider.coordinate(withNormalizedOffset: CGVector(dx: 0.8, dy: 0.5)))
        check("13", kept && forgotten() > at, "after a minute in the background: \(back)% was \(at)%, after a drag \(forgotten())%")
    }

    func test3Save() {
        _ = load()
        for (b, file) in [("Save picture", "Astronaut-memory"), ("Save memory (JSON)", "Astronaut")] {
            reach(button(b)); button(b).tap()
            let ok = safari.buttons["Download"].firstMatch
            check("14", ok.waitForExistence(timeout: 10), "\(b): Safari asks whether to download \(file)")
            if ok.exists { ok.tap() }
            Thread.sleep(forTimeInterval: 3)
        }
        let files = XCUIApplication(bundleIdentifier: "com.apple.DocumentsApp")
        files.launch(); Thread.sleep(forTimeInterval: 2)
        for b in ["Done", "Close", "xmark"] where Self.simulated && files.buttons[b].firstMatch.exists { files.buttons[b].firstMatch.tap() }
        for file in ["Astronaut-memory", "Astronaut"] {
            if file == "Astronaut" { files.terminate(); files.launch(); Thread.sleep(forTimeInterval: 2) }
            if files.buttons["Recents"].firstMatch.waitForExistence(timeout: 5) { files.buttons["Recents"].firstMatch.tap() }
            let e = files.cells.matching(NSPredicate(format: "label ==[c] %@ OR label BEGINSWITH[c] %@ OR label BEGINSWITH[c] %@ OR identifier BEGINSWITH[c] %@", file, file + ",", file + ".", file + ",")).firstMatch
            let found = e.waitForExistence(timeout: 10)
            if !found { say("cells " + files.cells.allElementsBoundByIndex.prefix(8).map { "\($0.label.prefix(40))|\($0.identifier.prefix(40))" }.filter { $0.contains("stronaut") }.joined(separator: " ; ")) }
            check("14", found, "\(file) is in the Files app")
            if found {
                e.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.35)).tap(); Thread.sleep(forTimeInterval: 8)
                let preview = XCUIApplication(bundleIdentifier: "com.apple.Preview"), app = preview.state == .runningForeground ? preview : files
                let words = app.descendants(matching: .any).matching(NSPredicate(format: "value CONTAINS 'schema_version' OR label CONTAINS 'schema_version'")).firstMatch
                let png = app.screenshot().image, shades = Self.shades(png), ok = file == "Astronaut" ? words.exists : shades > 100 && !words.exists
                check("14", ok, "opened \(file) in \(app === preview ? "Preview" : "Files"), \(shades) shades on screen, memory text \(words.exists)")
                if ok || Self.simulated { let shot = XCTAttachment(image: png); shot.name = "open-" + file; shot.lifetime = .keepAlways; self.add(shot) }
                files.activate(); Thread.sleep(forTimeInterval: 1)
                for b in ["Done", "Close", "Back", "BackButton"] where files.buttons[b].firstMatch.exists { files.buttons[b].firstMatch.tap(); break }
                Thread.sleep(forTimeInterval: 1)
            }
        }
    }

    func test4Audit() throws {
        _ = load()
        var issues: [String] = []
        try safari.performAccessibilityAudit { i in
            if let e = i.element, self.web.frame.contains(e.frame), !e.label.isEmpty { issues.append("\(i.compactDescription) [\(e.label.prefix(50))]") }
            return true
        }
        say("AUDIT \(issues.count): \(issues)")
        let nameless = [web.buttons, web.sliders, web.textFields, web.popUpButtons].flatMap { $0.allElementsBoundByIndex }.filter { $0.label.isEmpty }
        check("17 (names only)", nameless.isEmpty, "controls without a name: \(nameless.count)")
    }
}
