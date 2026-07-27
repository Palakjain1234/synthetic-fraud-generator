import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  ArcElement,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
} from "chart.js";
import "./Charts.css";
import { Bar, Doughnut } from "react-chartjs-2";

ChartJS.register(
  CategoryScale,
  LinearScale,
  BarElement,
  ArcElement,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
);

function Charts() {
  const barData = {
    labels: [
      "Original",
      "Synthetic"
    ],
    datasets: [
      {
        label: "Records",
        data: [100000, 100000],
        backgroundColor: [
          "#3b82f6",
          "#10b981",
        ],
      },
    ],
  };

  const doughnutData = {
    labels: [
      "Utility",
      "Privacy",
      "Accuracy",
    ],
    datasets: [
      {
        data: [95, 98, 97],
        backgroundColor: [
          "#3b82f6",
          "#10b981",
          "#8b5cf6",
        ],
      },
    ],
  };

  return (
    <div className="charts">

      <div className="chart-card">

        <h2>Dataset Comparison</h2>

        <Bar data={barData} />

      </div>

      <div className="chart-card">

        <h2>Quality Metrics</h2>

        <Doughnut data={doughnutData} />

      </div>

    </div>
  );
}

export default Charts;