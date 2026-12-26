/**
 * Two surfaces, one app: the public front page and the pit wall dashboard.
 * They share the tokens, the primitives and the API client.
 *
 * The pit wall is lazy-loaded because it pulls in recharts, which is most of
 * the bundle and which the front page never draws with.
 */

import { lazy, Suspense } from "react";
import { Route, Routes } from "react-router-dom";
import { accentVars, DEFAULT_ACCENT } from "./design/theme";
import { SplashPage } from "./splash/SplashPage";

const PitWall = lazy(() => import("./pitwall/PitWall").then((m) => ({ default: m.PitWall })));

export function App() {
  return (
    <div style={accentVars(DEFAULT_ACCENT)}>
      <Routes>
        <Route path="/" element={<SplashPage />} />
        <Route
          path="/pitwall/*"
          element={
            <Suspense fallback={null}>
              <PitWall />
            </Suspense>
          }
        />
      </Routes>
    </div>
  );
}
