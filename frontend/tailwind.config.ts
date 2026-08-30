import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        surface: "#0d1117",
        panel: "#161b22",
        border: "#21262d",
        accent: "#58a6ff",
        bull: "#3fb950",
        bear: "#f85149",
        muted: "#8b949e",
      },
      fontFamily: {
        mono: ["JetBrains Mono", "Fira Code", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
