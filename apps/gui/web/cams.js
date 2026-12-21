// Which camera setup a video was filmed with, and so which service it lives on.
//
//   static  one fixed camera (or a split screen of fixed cameras): calibrated on the rink, then
//           analysed by the game state service (services/gamestate, facades/single.js); its throws
//           are on the gamesheets (sheets.html) and in the player
//   multi   footage that cuts between camera angles: no calibration, analysed straight away by the
//           LLM video service (services/llm-video, facades/multi.js); its throws are in the player
//
// The camera is chosen when the video is added (index.html), and the video is uploaded to that
// service. The two services keep separate lists, so a page names a video by its id and its camera:
// ?v=<id>&cam=static|multi (static when cam is missing). Load it after the facades.
"use strict";

const Cams = (() => {
  const NAME = { static: "Static camera", multi: "Multi-camera" };
  const cam = (x) => x === "multi" ? "multi" : "static";
  return {
    NAME,
    LIST: ["static", "multi"],
    // this page's camera (?cam=)
    fromURL: () => cam(new URLSearchParams(location.search).get("cam")),
    // the facade of a camera's service
    facade: (c) => cam(c) === "multi" ? Multi : Single,
    // the service's mode name (Modes, MODES_API.md)
    mode: (c) => cam(c) === "multi" ? "multi" : "single",
    // a page of one video; extra: more query, e.g. "&t=12.5"
    href: (page, id, c, extra) => `${page}?v=${encodeURIComponent(id)}&cam=${cam(c)}${extra || ""}`,
  };
})();
