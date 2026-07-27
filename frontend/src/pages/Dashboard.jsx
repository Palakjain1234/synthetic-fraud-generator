import "./Dashboard.css";
import { Link } from "react-router-dom";
import {
  FaHome,
  FaUpload,
  FaRobot,
  FaMagic,
  FaChartBar,
  FaDownload,
  FaUser,
  FaCog,
  FaBell,
  FaDatabase,
  FaShieldAlt,
  FaClock
} from "react-icons/fa";

import Charts from "../components/Charts";

function Dashboard() {
  return (
    <div className="dashboard">

      {/* ================= Sidebar ================= */}

      <aside className="sidebar">

        <div className="logo">

          <h2>SynGenAI</h2>

          <p>AI Synthetic Data Generator</p>

        </div>

        <ul>

          <li className="active">
            <Link to="/dashboard">
              <FaHome /> Dashboard
            </Link>
          </li>

          <li>
            <Link to="/upload">
              <FaUpload /> Upload Dataset
            </Link>
          </li>

          <li>
            <Link to="/train">
              <FaRobot /> Train CTGAN
            </Link>
          </li>

          <li>
            <Link to="/generate">
              <FaMagic /> Generate Data
            </Link>
          </li>

          <li>
            <Link to="/evaluation">
              <FaChartBar /> Evaluation
            </Link>
          </li>

          <li>
            <Link to="/download">
              <FaDownload /> Download
            </Link>
          </li>

          <li>
            <Link to="/profile">
              <FaUser /> Profile
            </Link>
          </li>

          <li>
            <Link to="/settings">
              <FaCog /> Settings
            </Link>
          </li>

        </ul>

      </aside>

      {/* ================= Main Content ================= */}

      <main className="main-content">

        {/* Top Bar */}

        <div className="topbar">

          <div>

            <h1>Dashboard</h1>

            <p>
              Welcome back! Monitor your AI synthetic data generation workflow.
            </p>

          </div>

          <div className="profile">

            <FaBell className="bell" />

            <img
              src="https://i.pravatar.cc/60"
              alt="Profile"
            />

          </div>

        </div>

        {/* KPI Cards */}

        <section className="cards">

          <div className="card">

            <FaDatabase className="card-icon"/>

            <h3>Total Datasets</h3>

            <h1>12</h1>

            <p>Uploaded Successfully</p>

          </div>

          <div className="card">

            <FaRobot className="card-icon"/>

            <h3>Models Trained</h3>

            <h1>8</h1>

            <p>CTGAN Completed</p>

          </div>

          <div className="card">

            <FaShieldAlt className="card-icon"/>

            <h3>Privacy Score</h3>

            <h1>98%</h1>

            <p>Excellent</p>

          </div>

          <div className="card">

            <FaClock className="card-icon"/>

            <h3>Training Time</h3>

            <h1>18m</h1>

            <p>Average Runtime</p>

          </div>

        </section>

        {/* Charts */}

        <Charts />

        {/* Recent Activity + Status */}

        <section className="dashboard-grid">

          <div className="activity">

            <h2>Recent Activity</h2>

            <ul>

              <li>✅ Uploaded BAF.csv</li>

              <li>🤖 CTGAN Training Completed</li>

              <li>⚡ Generated 100,000 Synthetic Records</li>

              <li>📊 Evaluation Completed</li>

              <li>📥 Download Ready</li>

            </ul>

          </div>

          <div className="status">

            <h2>Model Status</h2>

            <div className="status-card">

              <h3>CTGAN</h3>

              <p>🟢 Ready</p>

            </div>

            <div className="status-card">

              <h3>GPU</h3>

              <p>🟢 Connected</p>

            </div>

            <div className="status-card">

              <h3>Epoch</h3>

              <p>300 / 300</p>

            </div>

            <div className="status-card">

              <h3>Utility Score</h3>

              <p>95%</p>

            </div>

          </div>

        </section>

        {/* Workflow */}

        <section className="workflow">

          <h2>Project Workflow</h2>

          <div className="workflow-container">

            <div className="workflow-card">

              <h3>1. Upload</h3>

              <p>Upload your dataset</p>

              <Link to="/upload">

                <button>

                  Open

                </button>

              </Link>

            </div>

            <div className="workflow-card">

              <h3>2. Train</h3>

              <p>Train CTGAN Model</p>

              <Link to="/train">

                <button>

                  Train

                </button>

              </Link>

            </div>

            <div className="workflow-card">

              <h3>3. Generate</h3>

              <p>Create Synthetic Dataset</p>

              <Link to="/generate">

                <button>

                  Generate

                </button>

              </Link>

            </div>

            <div className="workflow-card">

              <h3>4. Evaluate</h3>

              <p>Check Quality Metrics</p>

              <Link to="/evaluation">

                <button>

                  Evaluate

                </button>

              </Link>

            </div>

          </div>

        </section>

        {/* Quick Actions */}

        <section className="quick-actions">

          <h2>Quick Actions</h2>

          <div className="buttons">

            <Link to="/upload">
              <button>Upload Dataset</button>
            </Link>

            <Link to="/train">
              <button>Train Model</button>
            </Link>

            <Link to="/generate">
              <button>Generate Data</button>
            </Link>

            <Link to="/download">
              <button>Download CSV</button>
            </Link>

          </div>

        </section>

      </main>

    </div>
  );
}

export default Dashboard;