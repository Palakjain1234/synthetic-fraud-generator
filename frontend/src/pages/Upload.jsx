import "./Upload.css";
import { useState } from "react";

function Upload() {

    const [file, setFile] = useState(null);

    const handleFile = (e) => {
        setFile(e.target.files[0]);
    };

    return (
        <div className="upload-page">

            <h1>Upload Dataset</h1>

            <div className="upload-box">

                <div className="upload-icon">
                    📂
                </div>

                <h2>Drag & Drop Dataset</h2>

                <p>CSV files only</p>

                <input
                    type="file"
                    accept=".csv"
                    onChange={handleFile}
                />

                {
                    file &&
                    <div className="file-card">

                        <h3>{file.name}</h3>

                        <p>
                            {(file.size / 1024).toFixed(2)} KB
                        </p>

                    </div>
                }

            </div>

        </div>
    );
}

export default Upload;