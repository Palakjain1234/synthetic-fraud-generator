import { useState, useEffect } from "react";
import "./Train.css";

function Train() {
  const [training, setTraining] = useState(false);
  const [progress, setProgress] = useState(0);
  const [epoch, setEpoch] = useState(0);

  useEffect(() => {
    let timer;

    if (training && progress < 100) {
      timer = setInterval(() => {
        setProgress((prev) => prev + 1);
        setEpoch((prev) => prev + 3);
      }, 120);
    }

    return () => clearInterval(timer);
  }, [training, progress]);

  const startTraining = () => {
    setTraining(true);
    setProgress(0);
    setEpoch(0);
  };

  return (
    <div className="train-page">

      <h1>CTGAN Model Training</h1>

      <div className="train-card">

        <h2>Model Information</h2>

        <div className="info-grid">

          <div>
            <span>Model</span>
            <h3>CTGAN</h3>
          </div>

          <div>
            <span>Dataset</span>
            <h3>BAF.csv</h3>
          </div>

          <div>
            <span>Device</span>
            <h3>GPU</h3>
          </div>

          <div>
            <span>Status</span>
            <h3>{training ? "Training..." : "Idle"}</h3>
          </div>

        </div>

        <button onClick={startTraining}>
          Start Training
        </button>

        <div className="progress-section">

          <div className="progress-header">
            <span>Training Progress</span>
            <span>{progress}%</span>
          </div>

          <div className="progress-bar">
            <div
              className="progress-fill"
              style={{ width: `${progress}%` }}
            ></div>
          </div>

          <p>Epoch : {epoch} / 300</p>

        </div>

      </div>

      <div className="logs">

        <h2>Training Logs</h2>

        <div className="log-box">

          {training ? (
            <>
              <p>Loading Dataset...</p>
              <p>Preprocessing Data...</p>
              <p>Initializing CTGAN...</p>
              <p>Training Epoch {epoch}</p>
            </>
          ) : (
            <p>Waiting to start training...</p>
          )}

        </div>

      </div>

    </div>
  );
}

export default Train;