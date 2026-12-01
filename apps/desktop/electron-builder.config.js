const extraResources = [
  {
    from: "../../dist/BiliMind",
    to: "backend/BiliMind"
  },
  {
    // Bundle the CLI so the installed desktop app ships a `bilimind` control
    // plane: `node resources/cli/bin/bilimind.js summarize <url>`.
    from: "../../packages/npx",
    to: "cli",
    filter: ["**/*", "!test/**", "!runtime/**", "!package-lock.json", "!*.tgz"]
  },
  process.platform === "win32"
    ? {
        from: "../../apps/desktop/build/icon.ico",
        to: "icon.ico"
      }
    : null
].filter(Boolean);

module.exports = {
  appId: "com.bilimind.desktop",
  productName: "BiliMind",
  artifactName: "${productName}-${version}-${os}-${arch}-Setup.${ext}",
  directories: {
    output: "../../dist/desktop"
  },
  files: [
    "dist-electron/**/*",
    "announcement.md"
  ],
  extraResources,
  mac: {
    target: ["dmg", "zip"],
    artifactName: "${productName}-${version}-${os}-${arch}.${ext}",
    icon: "../../apps/desktop/build/icon.icns",
    category: "public.app-category.productivity",
    hardenedRuntime: false,
    gatekeeperAssess: false
  },
  dmg: {
    sign: false,
    artifactName: "${productName}-${version}-${os}-${arch}.${ext}"
  },
  win: {
    target: [
      {
        target: "nsis",
        arch: ["x64"]
      }
    ],
    icon: "../../apps/desktop/build/icon.ico"
  },
  nsis: {
    oneClick: false,
    allowToChangeInstallationDirectory: true,
    allowElevation: true,
    createDesktopShortcut: true,
    perMachine: false,
    shortcutName: "BiliMind",
    uninstallDisplayName: "BiliMind",
    installerIcon: "../../apps/desktop/build/icon.ico",
    uninstallerIcon: "../../apps/desktop/build/icon.ico"
  },
  publish: {
    provider: "github",
    owner: "15727204357",
    repo: "BiliMind",
    releaseType: "release"
  }
};
