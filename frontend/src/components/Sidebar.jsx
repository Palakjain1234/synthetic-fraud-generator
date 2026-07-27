import {
  FaHome,
  FaUpload,
  FaRobot,
  FaChartBar,
  FaDownload,
  FaUser,
} from "react-icons/fa";

import { Link } from "react-router-dom";

function Sidebar() {
  return (
    <div className="w-64 h-screen bg-slate-900 text-white fixed">

      <div className="text-3xl font-bold p-6 text-center border-b">

        SynGenAI

      </div>

      <nav className="mt-8 flex flex-col gap-3 px-5">

        <Link to="/dashboard" className="flex items-center gap-3 p-3 rounded hover:bg-slate-700">
          <FaHome />
          Dashboard
        </Link>

        <Link to="/upload" className="flex items-center gap-3 p-3 rounded hover:bg-slate-700">
          <FaUpload />
          Upload Dataset
        </Link>

        <Link to="/train" className="flex items-center gap-3 p-3 rounded hover:bg-slate-700">
          <FaRobot />
          Train Model
        </Link>

        <Link to="/evaluation" className="flex items-center gap-3 p-3 rounded hover:bg-slate-700">
          <FaChartBar />
          Evaluation
        </Link>

        <Link to="/download" className="flex items-center gap-3 p-3 rounded hover:bg-slate-700">
          <FaDownload />
          Download
        </Link>

        <Link to="/profile" className="flex items-center gap-3 p-3 rounded hover:bg-slate-700">
          <FaUser />
          Profile
        </Link>

      </nav>

    </div>
  );
}

export default Sidebar;