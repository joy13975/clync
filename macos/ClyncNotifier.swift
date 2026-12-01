import AppKit
import UserNotifications

struct Options {
    var title: String?
    var subtitle: String = ""
    var body: String = ""
    var sound: String?
    var group: String?
    var openPath: String?
    var checkAuth: Bool = false
}

func parseArgs(_ args: [String]) -> Options {
    var opts = Options()
    var i = 1
    while i < args.count {
        let flag = args[i]
        let next = (i + 1 < args.count) ? args[i + 1] : nil
        switch flag {
        case "--title":
            opts.title = next; i += 2
        case "--subtitle":
            opts.subtitle = next ?? ""; i += 2
        case "--body":
            opts.body = next ?? ""; i += 2
        case "--sound":
            opts.sound = next; i += 2
        case "--group":
            opts.group = next; i += 2
        case "--open":
            opts.openPath = next; i += 2
        case "--check-auth":
            opts.checkAuth = true; i += 1
        default:
            i += 1
        }
    }
    return opts
}

final class Delegate: NSObject, NSApplicationDelegate, UNUserNotificationCenterDelegate {
    let center = UNUserNotificationCenter.current()
    let opts: Options
    var handledAction = false

    init(opts: Options) {
        self.opts = opts
    }

    func finish(_ code: Int32 = 0, delay: TimeInterval = 0.25) {
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
            exit(code)
        }
    }

    func postNotification(title: String) {
        let content = UNMutableNotificationContent()
        content.title = title
        if !opts.subtitle.isEmpty {
            content.subtitle = opts.subtitle
        }
        content.body = opts.body
        if let sound = opts.sound, !sound.isEmpty {
            content.sound = UNNotificationSound(named: UNNotificationSoundName(sound))
        } else {
            content.sound = .default
        }
        if let openPath = opts.openPath, !openPath.isEmpty {
            content.userInfo = ["open": openPath]
        }
        let reqID = opts.group ?? UUID().uuidString
        let request = UNNotificationRequest(identifier: reqID, content: content, trigger: nil)
        center.add(request) { addError in
            if let addError = addError {
                fputs("ClyncNotifier delivery error: \(addError.localizedDescription)\n", stderr)
                self.finish(1)
            } else {
                self.finish(0)
            }
        }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        center.delegate = self
        if opts.checkAuth {
            center.getNotificationSettings { settings in
                let label: String
                switch settings.authorizationStatus {
                case .authorized: label = "authorized"
                case .provisional: label = "provisional"
                case .denied: label = "denied"
                case .notDetermined: label = "notDetermined"
                default: label = "other(\(settings.authorizationStatus.rawValue))"
                }
                print(label)
                exit(0)
            }
            return
        }
        guard let title = opts.title else {
            DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
                if !self.handledAction { exit(0) }
            }
            return
        }
        // Bail out cleanly if macOS holds the first-run permission prompt open past 60s.
        DispatchQueue.main.asyncAfter(deadline: .now() + 60.0) {
            fputs("ClyncNotifier timed out waiting for notification authorization\n", stderr)
            exit(3)
        }
        center.getNotificationSettings { settings in
            switch settings.authorizationStatus {
            case .authorized, .provisional:
                self.postNotification(title: title)
            case .denied:
                fputs("ClyncNotifier notifications disabled in System Settings\n", stderr)
                self.finish(2)
            default:
                self.center.requestAuthorization(options: [.alert, .sound]) { granted, error in
                    if let error = error {
                        fputs("ClyncNotifier auth error: \(error.localizedDescription)\n", stderr)
                        self.finish(1)
                    } else if !granted {
                        fputs("ClyncNotifier notifications denied\n", stderr)
                        self.finish(2)
                    } else {
                        self.postNotification(title: title)
                    }
                }
            }
        }
    }

    func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        willPresent notification: UNNotification,
        withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void
    ) {
        completionHandler([.banner, .list, .sound])
    }

    func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        didReceive response: UNNotificationResponse,
        withCompletionHandler completionHandler: @escaping () -> Void
    ) {
        handledAction = true
        if let path = response.notification.request.content.userInfo["open"] as? String, !path.isEmpty {
            NSWorkspace.shared.open(URL(fileURLWithPath: path))
        }
        completionHandler()
        finish(0, delay: 0.3)
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let delegate = Delegate(opts: parseArgs(CommandLine.arguments))
app.delegate = delegate
app.run()
