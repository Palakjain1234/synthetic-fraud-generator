import "./Evaluation.css";

function Evaluation() {
  return (
    <div className="evaluation-page">

      <h1>Model Evaluation</h1>

      <p className="subtitle">
        Compare Original Dataset vs Synthetic Dataset
      </p>

      {/* KPI Cards */}

      <div className="metric-grid">

        <div className="metric-card">
          <h3>Accuracy</h3>
          <h1>97.8%</h1>
          <p>Model Performance</p>
        </div>

        <div className="metric-card">
          <h3>Privacy Score</h3>
          <h1>98%</h1>
          <p>Low Disclosure Risk</p>
        </div>

        <div className="metric-card">
          <h3>Utility Score</h3>
          <h1>95%</h1>
          <p>Data Usability</p>
        </div>

        <div className="metric-card">
          <h3>Similarity</h3>
          <h1>96%</h1>
          <p>Distribution Match</p>
        </div>

      </div>

      {/* Dataset Comparison */}

      <div className="comparison">

        <h2>Dataset Comparison</h2>

        <table>

          <thead>
            <tr>
              <th>Metric</th>
              <th>Original</th>
              <th>Synthetic</th>
            </tr>
          </thead>

          <tbody>

            <tr>
              <td>Rows</td>
              <td>100000</td>
              <td>100000</td>
            </tr>

            <tr>
              <td>Columns</td>
              <td>32</td>
              <td>32</td>
            </tr>

            <tr>
              <td>Fraud Rate</td>
              <td>8.7%</td>
              <td>8.6%</td>
            </tr>

            <tr>
              <td>Missing Values</td>
              <td>0%</td>
              <td>0%</td>
            </tr>

          </tbody>

        </table>

      </div>

      {/* Quality */}

      <div className="quality">

        <h2>Quality Assessment</h2>

        <div className="quality-card success">
          ✅ Statistical Distribution Preserved
        </div>

        <div className="quality-card success">
          ✅ Correlation Maintained
        </div>

        <div className="quality-card success">
          ✅ Privacy Protected
        </div>

        <div className="quality-card warning">
          ⚠ Slight Difference in Minority Class Distribution
        </div>

      </div>

    </div>
  );
}

export default Evaluation;