import "./Settings.css";
import { useState } from "react";

function Settings() {

  const [theme, setTheme] = useState("Dark");
  const [notifications, setNotifications] = useState(true);

  return (
    <div className="settings-page">

      <div className="settings-card">

        <h1>Settings</h1>

        <div className="setting">

          <label>Theme</label>

          <select
            value={theme}
            onChange={(e) => setTheme(e.target.value)}
          >
            <option>Dark</option>
            <option>Light</option>
          </select>

        </div>

        <div className="setting">

          <label>Email Notifications</label>

          <input
            type="checkbox"
            checked={notifications}
            onChange={() => setNotifications(!notifications)}
          />

        </div>

        <div className="setting">

          <label>Model</label>

          <select>
            <option>CTGAN</option>
            <option>TVAE</option>
            <option>Gaussian Copula</option>
          </select>

        </div>

        <button>
          Save Changes
        </button>

      </div>

    </div>
  );
}

export default Settings;