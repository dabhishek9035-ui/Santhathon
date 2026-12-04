import { useEffect, useRef, useState } from "react";
import { Icon } from "./Icon";
import { specimen } from "../atlas";

export function ImageUploader({
  file,
  busy,
  select,
  analyze,
}: {
  file: File | null;
  busy: boolean;
  select: (file: File) => void;
  analyze: () => void;
}) {
  const picker = useRef<HTMLInputElement>(null);
  const [url, setUrl] = useState("");
  const [drag, setDrag] = useState(false);
  const [sampleError, setSampleError] = useState("");
  const [fetching, setFetching] = useState(false);
  useEffect(() => {
    if (!file) {
      setUrl("");
      return;
    }
    const object = URL.createObjectURL(file);
    setUrl(object);
    return () => URL.revokeObjectURL(object);
  }, [file]);
  const disabled = busy || fetching;
  async function sample() {
    setFetching(true);
    setSampleError("");
    try {
      const res = await fetch(specimen("nv"));
      if (!res.ok) throw Error();
      select(
        new File([await res.blob()], "HAM10000-ISIC_0031588.jpg", {
          type: "image/jpeg",
        }),
      );
    } catch {
      setSampleError(
        "The sample could not be loaded. Choose an image from your device.",
      );
    } finally {
      setFetching(false);
    }
  }
  return (
    <section className="panel upload">
      <div className="panelhead">
        <h2>Image scanner</h2>
        <Icon name="scan" />
      </div>
      <input
        ref={picker}
        type="file"
        hidden
        accept=".jpg,.jpeg,.png"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) select(f);
          e.target.value = "";
        }}
      />
      <div
        className={"drop " + (drag ? "drag" : "")}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(!disabled);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          if (!disabled && e.dataTransfer.files[0])
            select(e.dataTransfer.files[0]);
        }}
      >
        {url ? (
          <img className="preview" src={url} alt="Selected lesion" />
        ) : (
          <span className="uploadIcon">
            <Icon name="upload" size={26} />
          </span>
        )}
        <h3>{file ? file.name : "Drop your lesion image here"}</h3>
        <p>
          {file
            ? "Ready for analysis"
            : "Dermoscopic image · JPG or PNG · Up to 10 MB"}
        </p>
        <button
          className="primary"
          disabled={disabled}
          onClick={() => picker.current?.click()}
        >
          <Icon name="image" />
          {file ? "Change image" : "Choose image"}
        </button>
      </div>
      <div className="uploadFoot">
        {file ? (
          <button className="primary" disabled={disabled} onClick={analyze}>
            <Icon name="scan" />
            {busy ? "Analyzing…" : "Analyze image"}
          </button>
        ) : (
          <>
            <span>Exploring the scanner?</span>
            <button className="link" disabled={disabled} onClick={sample}>
              Try a sample <Icon name="arrow" size={15} />
            </button>
          </>
        )}
      </div>
      <small>
        Completed reports are saved in this browser. Uploaded images are
        excluded from history.
      </small>
      {sampleError && <p role="alert">{sampleError}</p>}
    </section>
  );
}
