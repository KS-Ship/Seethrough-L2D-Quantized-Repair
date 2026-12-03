import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
  name: "live2d.post.download",
  async nodeCreated(node) {
    if (node.comfyClass !== "Live2D_PostProcess") return;

    const btn = node.addWidget("button", "Download Final PSD", null, () => {
      const w = node.widgets?.find((x) => x.name === "prefix");
      const prefix = w && w.value ? w.value : "live2d_final";
      const url = api.apiURL(
        `/view?filename=${encodeURIComponent(prefix + ".psd")}&type=output&subfolder=live2d_post&t=${Date.now()}`
      );
      window.open(url, "_blank");
    });
    btn.serialize = false;
  },
});
