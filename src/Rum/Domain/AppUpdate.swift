import AppKit
import Foundation
import Observation

/// Strict SemVer 2.0.0 representation for release comparison (e.g. `v1.5.1`, `1.6.0-beta.1`).
struct SemanticVersion: Sendable, Equatable, Hashable, Comparable, CustomStringConvertible {
    let major: Int
    let minor: Int
    let patch: Int
    let prerelease: [String]

    init(major: Int, minor: Int, patch: Int, prerelease: [String] = []) {
        self.major = max(0, major)
        self.minor = max(0, minor)
        self.patch = max(0, patch)
        self.prerelease = prerelease
    }

    init?(parsing raw: String) {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.hasPrefix("v") || text.hasPrefix("V") {
            text.removeFirst()
        }
        if let plus = text.firstIndex(of: "+") {
            text = String(text[..<plus])
        }
        guard !text.isEmpty else { return nil }
        let corePart: String
        let prereleasePart: [String]
        if let dash = text.firstIndex(of: "-") {
            corePart = String(text[..<dash])
            let suffix = String(text[text.index(after: dash)...])
            let parts = suffix.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
            guard !parts.isEmpty, parts.allSatisfy({ !$0.isEmpty }) else { return nil }
            prereleasePart = parts
        } else {
            corePart = text
            prereleasePart = []
        }
        let numbers = corePart.split(separator: ".", omittingEmptySubsequences: false)
        guard numbers.count == 2 || numbers.count == 3 else { return nil }
        guard let major = Int(numbers[0]), major >= 0,
            let minor = Int(numbers[1]), minor >= 0
        else { return nil }
        let patch: Int
        if numbers.count == 3 {
            guard let parsedPatch = Int(numbers[2]), parsedPatch >= 0 else { return nil }
            patch = parsedPatch
        } else {
            patch = 0
        }
        self.major = major
        self.minor = minor
        self.patch = patch
        self.prerelease = prereleasePart
    }

    var description: String {
        let base = "\(major).\(minor).\(patch)"
        return prerelease.isEmpty ? base : "\(base)-\(prerelease.joined(separator: "."))"
    }

    static func < (lhs: Self, rhs: Self) -> Bool {
        if lhs.major != rhs.major { return lhs.major < rhs.major }
        if lhs.minor != rhs.minor { return lhs.minor < rhs.minor }
        if lhs.patch != rhs.patch { return lhs.patch < rhs.patch }
        if lhs.prerelease.isEmpty && rhs.prerelease.isEmpty { return false }
        if lhs.prerelease.isEmpty { return false }
        if rhs.prerelease.isEmpty { return true }
        for (left, right) in zip(lhs.prerelease, rhs.prerelease) where left != right {
            switch (Int(left), Int(right)) {
            case (let l?, let r?):
                return l < r
            case (_?, nil):
                return true
            case (nil, _?):
                return false
            case (nil, nil):
                return left < right
            }
        }
        return lhs.prerelease.count < rhs.prerelease.count
    }
}

struct AppVersionInfo: Sendable, Equatable {
    let marketingVersion: String
    let buildNumber: String
    let semanticVersion: SemanticVersion?

    static let semanticVersionInfoKey = "RumSemanticVersion"

    static var current: Self {
        from(infoDictionary: Bundle.main.infoDictionary)
    }

    static func from(infoDictionary info: [String: Any]?) -> Self {
        let marketing = (info?["CFBundleShortVersionString"] as? String)?.trimmingCharacters(
            in: .whitespacesAndNewlines)
        let semanticRaw = (info?[semanticVersionInfoKey] as? String)?.trimmingCharacters(
            in: .whitespacesAndNewlines)
        let build = (info?["CFBundleVersion"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedMarketing = (marketing?.isEmpty == false ? marketing! : "1.1.0")
        let resolvedBuild = (build?.isEmpty == false ? build! : "1")
        let parsedSemantic =
            semanticRaw.flatMap { $0.isEmpty ? nil : SemanticVersion(parsing: $0) }
            ?? SemanticVersion(parsing: resolvedMarketing)
        return Self(
            marketingVersion: resolvedMarketing,
            buildNumber: resolvedBuild,
            semanticVersion: parsedSemantic)
    }

    var displayLabel: String {
        let raw = semanticVersion?.description ?? marketingVersion
        let prefix = raw.hasPrefix("v") ? raw : "v\(raw)"
        return BuildFeatures.developmentTools ? "\(prefix) (dev)" : prefix
    }
}

struct AvailableReleaseUpdate: Sendable, Equatable {
    let version: SemanticVersion
    let tagName: String
    let title: String
    let releaseURL: URL
    let notesSummary: String?
}

struct ReleaseUpdateChecker: Sendable {
    static let repositoryPath = "thanhsondev/RUM-NRVideo"
    static let releasesPageURL = URL(string: "https://github.com/\(repositoryPath)/releases/latest")!
    static let latestAPIURL = URL(string: "https://api.github.com/repos/\(repositoryPath)/releases/latest")!
    static let automaticCheckInterval: TimeInterval = 24 * 60 * 60

    private struct GitHubReleasePayload: Decodable {
        let tagName: String
        let name: String?
        let htmlURL: String?
        let draft: Bool?
        let prerelease: Bool?
        let body: String?

        enum CodingKeys: String, CodingKey {
            case tagName = "tag_name"
            case name
            case htmlURL = "html_url"
            case draft
            case prerelease
            case body
        }
    }

    static let isDisabledByEnvironment =
        ProcessInfo.processInfo.environment["RUM_DISABLE_UPDATE_CHECK"] == "1"

    static func fetchLatest(
        currentVersion: SemanticVersion, session: URLSession = .shared
    ) async throws -> AvailableReleaseUpdate? {
        var request = URLRequest(url: latestAPIURL, cachePolicy: .reloadIgnoringLocalCacheData)
        request.httpMethod = "GET"
        request.timeoutInterval = 15
        request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        request.setValue("Rum-MACOS/\(currentVersion)", forHTTPHeaderField: "User-Agent")
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw URLError(.badServerResponse)
        }
        return try parseRelease(data: data, currentVersion: currentVersion)
    }

    static func shouldRunAutomaticCheck(lastCheckedAt: Date?, now: Date = Date()) -> Bool {
        guard !isDisabledByEnvironment else { return false }
        guard let lastCheckedAt else { return true }
        return now.timeIntervalSince(lastCheckedAt) >= automaticCheckInterval
    }

    static func parseRelease(
        data: Data, currentVersion: SemanticVersion
    ) throws -> AvailableReleaseUpdate? {
        let payload = try JSONDecoder().decode(GitHubReleasePayload.self, from: data)
        guard payload.draft != true, payload.prerelease != true else { return nil }
        guard let remoteVersion = SemanticVersion(parsing: payload.tagName) else { return nil }
        guard remoteVersion > currentVersion else { return nil }
        let releaseURL = validatedReleaseURL(payload.htmlURL) ?? releasesPageURL
        let cleanTitle =
            payload.name?.trimmingCharacters(in: .whitespacesAndNewlines).nilIfEmpty ?? "Rum \(payload.tagName)"
        let summary = payload.body?
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .first(where: { !$0.isEmpty && !$0.hasPrefix("#") })
        return AvailableReleaseUpdate(
            version: remoteVersion,
            tagName: payload.tagName,
            title: cleanTitle,
            releaseURL: releaseURL,
            notesSummary: summary)
    }

    static func validatedReleaseURL(_ raw: String?) -> URL? {
        guard let raw, let url = URL(string: raw),
            url.scheme?.lowercased() == "https",
            url.host?.lowercased() == "github.com",
            url.user == nil, url.password == nil
        else { return nil }
        let components = url.pathComponents
        guard !components.contains(".."), !components.contains(".") else { return nil }
        let normalizedPath = url.standardized.path
        let releasesPrefix = "/\(repositoryPath)/releases"
        guard normalizedPath == releasesPrefix || normalizedPath.hasPrefix("\(releasesPrefix)/") else {
            return nil
        }
        return url
    }
}

extension String {
    fileprivate var nilIfEmpty: String? { isEmpty ? nil : self }
}

@MainActor
@Observable
final class AppUpdateController {
    enum State: Equatable {
        case idle
        case checking
        case upToDate
        case available(AvailableReleaseUpdate)
        case failed(String)
    }

    private static let lastCheckedKey = "app.rum.macos.update.lastCheckedAt"

    let currentVersion: AppVersionInfo
    private let defaults: UserDefaults
    @ObservationIgnored
    private var task: Task<Void, Never>?
    var state: State = .idle
    var presentsResult = false

    init(currentVersion: AppVersionInfo = .current, defaults: UserDefaults = .standard) {
        self.currentVersion = currentVersion
        self.defaults = defaults
    }

    deinit { task?.cancel() }

    func checkNow() {
        presentsResult = true
        runCheck()
    }

    func checkAutomaticallyIfNeeded() {
        guard !presentsResult,
            ReleaseUpdateChecker.shouldRunAutomaticCheck(
                lastCheckedAt: defaults.object(forKey: Self.lastCheckedKey) as? Date)
        else { return }
        runCheck(showResultWhenAvailable: true)
    }

    func dismissResult() {
        presentsResult = false
    }

    func openRelease() {
        guard case .available(let update) = state else { return }
        NSWorkspace.shared.open(update.releaseURL)
    }

    private func runCheck(showResultWhenAvailable: Bool = false) {
        task?.cancel()
        state = .checking
        task = Task { [weak self] in
            guard let self else { return }
            guard !ReleaseUpdateChecker.isDisabledByEnvironment else {
                state = .failed("Update checks are disabled for this launch.")
                return
            }
            do {
                let version =
                    currentVersion.semanticVersion ?? SemanticVersion(parsing: currentVersion.marketingVersion)
                    ?? SemanticVersion(major: 0, minor: 0, patch: 0)
                let update = try await ReleaseUpdateChecker.fetchLatest(currentVersion: version)
                guard !Task.isCancelled else { return }
                defaults.set(Date(), forKey: Self.lastCheckedKey)
                if let update {
                    state = .available(update)
                    if showResultWhenAvailable { presentsResult = true }
                } else {
                    state = .upToDate
                }
            } catch is CancellationError {
                // A newer manual check replaced this request.
            } catch {
                guard !Task.isCancelled else { return }
                state = .failed(error.localizedDescription)
            }
        }
    }
}
