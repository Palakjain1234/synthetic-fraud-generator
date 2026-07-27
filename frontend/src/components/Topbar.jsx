import { FaBell, FaSearch, FaUserCircle } from "react-icons/fa";

function Topbar() {
  return (
    <div className="ml-64 h-20 bg-white shadow flex items-center justify-between px-8">

      <div className="flex items-center gap-3">

        <FaSearch />

        <input
          placeholder="Search..."
          className="outline-none"
        />

      </div>

      <div className="flex gap-6 items-center">

        <FaBell size={20} />

        <FaUserCircle size={35} />

      </div>

    </div>
  );
}

export default Topbar;