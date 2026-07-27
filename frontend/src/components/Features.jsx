import "./Features.css";

function Features() {

    const features = [
        {
            title: "Secure",
            desc: "Privacy-preserving synthetic data generation."
        },
        {
            title: "Fast",
            desc: "Generate thousands of records within minutes."
        },
        {
            title: "Accurate",
            desc: "Maintain statistical similarity to original data."
        }
    ];

    return (

        <section id="features" className="features">

            <h2>Why SynGenAI?</h2>

            <div className="cards">

                {
                    features.map((item,index)=>(
                        <div className="card" key={index}>

                            <h3>{item.title}</h3>

                            <p>{item.desc}</p>

                        </div>
                    ))
                }

            </div>

        </section>

    );
}

export default Features;