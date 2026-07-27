// import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";

// import Signup from "./pages/Signup";
// import Login from "./pages/Login";
// import Dashboard from "./pages/Dashboard";
// import Upload from "./pages/Upload";
// import Train from "./pages/Train";
// import Generate from "./pages/Generate.jsx";
// import Evaluation from "./pages/Evaluation";
// import Download from "./pages/Download";
// import Profile from "./pages/Profile";
// import Settings from "./pages/Settings";


// function App() {

//   const user = JSON.parse(localStorage.getItem("user"));

//   return (
//     <BrowserRouter>

//       <Routes>

//         <Route
//           path="/"
//           element={
//             user ? <Navigate to="/login" /> : <Navigate to="/signup" />
//           }
//         />

//         <Route path="/signup" element={<Signup />} />

//         <Route path="/login" element={<Login />} />

//         <Route path="/dashboard" element={<Dashboard />} />

//         <Route path="/upload" element={<Upload />} />

//         <Route path="/train" element={<Train />} />

//         <Route path="/generate" element={<Generate />} />

//         <Route path="/evaluation" element={<Evaluation />} />

//         <Route path="/download" element={<Download />} />

//         <Route path="/profile" element={<Profile />} />

//         <Route path="/settings" element={<Settings />} />
//         <Route path="/generate" element={<Generate />} />

//       </Routes>

//     </BrowserRouter>
//   );
// }

// export default App;

import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";

import Signup from "./pages/Signup";
import Login from "./pages/Login";
import Dashboard from "./pages/Dashboard";
import Upload from "./pages/Upload";
import Train from "./pages/Train";
import Generate from "./pages/Generate";
import Evaluation from "./pages/Evaluation";
import Download from "./pages/Download";
import Profile from "./pages/Profile";
import Settings from "./pages/Settings";

function App() {
  // Check if the user has already signed up
  const user = JSON.parse(localStorage.getItem("user"));

  return (
    <BrowserRouter>
      <Routes>

        {/* Default Route */}
        <Route
          path="/"
          element={
            user ? <Navigate to="/login" replace /> : <Navigate to="/signup" replace />
          }
        />

        {/* Authentication */}
        <Route path="/signup" element={<Signup />} />
        <Route path="/login" element={<Login />} />

        {/* Main Pages */}
        <Route path="/dashboard" element={<Dashboard />} />
        <Route path="/upload" element={<Upload />} />
        <Route path="/train" element={<Train />} />
        <Route path="/generate" element={<Generate />} />
        <Route path="/evaluation" element={<Evaluation />} />
        <Route path="/download" element={<Download />} />
        <Route path="/profile" element={<Profile />} />
        <Route path="/settings" element={<Settings />} />

        {/* Redirect any unknown URL */}
        <Route path="*" element={<Navigate to="/" replace />} />

      </Routes>
    </BrowserRouter>
  );
}

export default App;