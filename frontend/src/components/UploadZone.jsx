import { useState, useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { Upload, CheckCircle, AlertCircle, Loader2 } from "lucide-react";

export default function UploadZone({ onUpload }) {
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);

  const onDrop = useCallback(
    async (files) => {
      if (!files.length || !onUpload) return;
      setUploading(true);
      setProgress(0);
      try {
        await onUpload(files[0], (e) => {
          if (e.total) setProgress(Math.round((e.loaded / e.total) * 100));
        });
      } finally {
        setUploading(false);
      }
    },
    [onUpload]
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      "image/jpeg": [".jpg", ".jpeg"],
      "image/png": [".png"],
      "video/mp4": [".mp4"],
      "video/x-msvideo": [".avi"],
      "video/quicktime": [".mov"],
    },
    maxSize: 500 * 1024 * 1024,
    multiple: false,
    disabled: uploading,
  });

  return (
    <div
      {...getRootProps()}
      className={`relative border-2 border-dashed rounded-2xl p-12 text-center cursor-pointer transition-all ${
        isDragActive
          ? "border-accent-400 bg-accent-500/10"
          : uploading
          ? "border-primary-600 bg-primary-800/30 cursor-wait"
          : "border-primary-600 hover:border-accent-500/50 hover:bg-primary-800/20"
      }`}
    >
      <input {...getInputProps()} />
      <div className="flex flex-col items-center gap-4">
        {uploading ? (
          <Loader2 className="w-12 h-12 text-accent-400 animate-spin" />
        ) : (
          <Upload className="w-12 h-12 text-primary-400" />
        )}
        <div>
          <p className="text-lg font-medium text-primary-100">
            {isDragActive ? "Drop it here!" : uploading ? "Uploading..." : "Drag & drop footage here"}
          </p>
          <p className="text-sm text-primary-400 mt-1">JPG, PNG, MP4, AVI, MOV — max 500 MB</p>
        </div>
        {uploading && (
          <div className="w-full max-w-xs">
            <div className="h-2 bg-primary-700 rounded-full overflow-hidden">
              <div
                className="h-full bg-accent-500 rounded-full transition-all duration-300"
                style={{ width: `${progress}%` }}
              />
            </div>
            <p className="text-xs text-accent-400 mt-1">{progress}%</p>
          </div>
        )}
      </div>
    </div>
  );
}
