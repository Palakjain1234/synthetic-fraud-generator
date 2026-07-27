import "./Generate.css";
import { useState } from "react";

function Generate() {
  const [records, setRecords] = useState(1000);
  const [generated, setGenerated] = useState(false);

  const handleGenerate = () => {
    setGenerated(false);

    setTimeout(() => {
      setGenerated(true);
      alert("Synthetic Data Generated Successfully!");
    }, 2000);
  };

  return (
    <div className="generate-page">

      <div className="generate-card">

        <h1>Generate Synthetic Data</h1>

        <p>
          Generate synthetic data using your trained CTGAN model.
        </p>

        <label>Number of Records</label>

        <input
          type="number"
          value={records}
          min="100"
          onChange={(e) => setRecords(e.target.value)}
        />

        <button onClick={handleGenerate}>
          Generate Data
        </button>

        {generated && (
          <div className="success-box">

            <h3>Generation Complete ✅</h3>

            <p>
              Successfully generated <b>{records}</b> synthetic records.
            </p>

          </div>
        )}

      </div>

    </div>
  );
}

export default Generate;