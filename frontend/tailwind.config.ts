import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Fira Sans"', "system-ui", "-apple-system", "sans-serif"],
        mono: ['"Fira Code"', "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        canvas: "#0b0f17",
        panel: "#111722",
        elevated: "#182030",
        kilnAmber: "#d97706",
      },
    },
  },
  plugins: [],
} satisfies Config;
