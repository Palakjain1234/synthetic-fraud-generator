import { useState } from "react";
import { useNavigate, Link } from "react-router-dom";
import "./Login.css";

function Login() {

  const navigate = useNavigate();

  const [email,setEmail]=useState("");
  const [password,setPassword]=useState("");

  const handleLogin=(e)=>{

    e.preventDefault();

    const user=JSON.parse(localStorage.getItem("user"));

    if(!user){

      alert("Please Signup First");
      navigate("/signup");
      return;

    }

    if(email===user.email && password===user.password){

      alert("Login Successful");

      navigate("/dashboard");

    }
    else{

      alert("Invalid Email or Password");

    }

  }

  return(

    <div className="auth-container">

      <div className="auth-box">

        <h1>Welcome Back</h1>

        <form onSubmit={handleLogin}>

          <input
            type="email"
            placeholder="Email"
            required
            value={email}
            onChange={(e)=>setEmail(e.target.value)}
          />

          <input
            type="password"
            placeholder="Password"
            required
            value={password}
            onChange={(e)=>setPassword(e.target.value)}
          />

          <button type="submit">

            Login

          </button>

        </form>

        <span>

          Don't have an account?

          <Link to="/signup"> Signup</Link>

        </span>

      </div>

    </div>

  );

}

export default Login;