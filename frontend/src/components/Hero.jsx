import "./Hero.css";

function Hero() {
  return (
    <section className="hero">

      <div className="hero-left">

        <h1>
          AI Powered <span>Synthetic Data Generator</span>
        </h1>

        <p>
          Generate high-quality synthetic datasets using CTGAN.
          Train AI models without exposing sensitive information.
        </p>

        <button>Get Started</button>

      </div>

      <div className="hero-right">

        <img
          src="/hero.png"
          alt="AI"
        />

      </div>

    </section>
  );
}

export default Hero;