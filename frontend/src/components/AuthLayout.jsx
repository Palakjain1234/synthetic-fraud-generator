import { Link } from "react-router-dom";

const AuthLayout = ({ title, subtitle, children }) => {
  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-100 via-white to-cyan-100 flex">

      {/* Left Side */}

      <div className="hidden lg:flex w-1/2 items-center justify-center p-12">

        <div>

          <h1 className="text-5xl font-bold text-blue-700 mb-6">
            SynGenAI
          </h1>

          <p className="text-xl text-gray-700 leading-9">

            AI Powered Synthetic Data Generator

          </p>

          <img
            src="https://illustrations.popsy.co/blue/data-report.svg"
            className="mt-12 w-[450px]"
            alt=""
          />

        </div>

      </div>

      {/* Right Side */}

      <div className="flex flex-1 items-center justify-center">

        <div className="bg-white shadow-2xl rounded-3xl p-10 w-[430px]">

          <h2 className="text-4xl font-bold mb-2">{title}</h2>

          <p className="text-gray-500 mb-8">{subtitle}</p>

          {children}

          <div className="mt-8 text-center text-sm">

            <Link to="/" className="text-blue-600">

              ← Back to Home

            </Link>

          </div>

        </div>

      </div>

    </div>
  );
};

export default AuthLayout;