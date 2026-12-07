import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

async function saveAs(node) {
  const w = node.widgets?.find((x) => x.name === "prefix");
  const prefix = w && w.value ? w.value : "live2d_final";
  const sub = node.widgets?.find((x) => x.name === "out_subdir")?.value || "live2d_post";
  const url = api.apiURL(
    `/view?filename=${encodeURIComponent(prefix + ".psd")}&type=output&subfolder=${encodeURIComponent(sub)}&t=${Date.now()}`
  );
  const resp = await fetch(url);
  if (!resp.ok) {
    alert(`未找到 ${prefix}.psd，请先运行一次。`);
    return;
  }
  const blob = await resp.blob();
  if (window.showSaveFilePicker) {
    const handle = await window.showSaveFilePicker({
      suggestedName: `${prefix}.psd`,
      types: [{ description: "Photoshop PSD", accept: { "image/vnd.adobe.photoshop": [".psd"] } }],
    });
    const writable = await handle.createWritable();
    await writable.write(blob);
    await writable.close();
  } else {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${prefix}.psd`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(a.href);
  }
}

app.registerExtension({
  name: "live2d.post.saveas",
  async nodeCreated(node) {
    if (node.comfyClass !== "Live2D_PostProcess") return;
    const btn = node.addWidget("button", "Save PSD As...", null, () => {
      saveAs(node).catch((e) => alert("保存失败：" + (e && e.message ? e.message : e)));
    });
    btn.serialize = false;
  },
});
