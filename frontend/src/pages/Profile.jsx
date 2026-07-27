import "./Profile.css";

function Profile() {
  return (
    <div className="profile-page">

      <div className="profile-card">

        <img
          src="https://i.pravatar.cc/120"
          alt="Profile"
          className="avatar"
        />

        <h1>Ravali Thippani</h1>

        <p>B.Tech CSE Student</p>

        <div className="details">

          <div className="detail">
            <h3>Email</h3>
            <span>ravali@example.com</span>
          </div>

          <div className="detail">
            <h3>Project</h3>
            <span>SynGenAI</span>
          </div>

          <div className="detail">
            <h3>Role</h3>
            <span>Developer</span>
          </div>

          <div className="detail">
            <h3>Technology</h3>
            <span>React + FastAPI + CTGAN</span>
          </div>

        </div>

        <button>Edit Profile</button>

      </div>

    </div>
  );
}

export default Profile;