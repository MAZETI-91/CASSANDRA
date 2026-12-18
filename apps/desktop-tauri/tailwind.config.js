/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Segoe UI Variable"', '"Segoe UI"', "Inter", "system-ui", "sans-serif"],
        mono: ['"Cascadia Code"', '"Consolas"', "monospace"],
      },
      colors: {
        brand: {
          50: "#eef7ff",
          100: "#d9ecff",
          200: "#bbe0ff",
          300: "#8ccdff",
          400: "#56b0ff",
          500: "#2e8eff",
          600: "#176ef5",
          700: "#1057e1",
          800: "#1447b6",
          900: "#173f8f",
        },
      },
    },
  },
  plugins: [],
};
