const InputField = ({ label, type, placeholder }) => {
  return (
    <div className="mb-5">

      <label className="block mb-2 font-medium">

        {label}

      </label>

      <input

        type={type}

        placeholder={placeholder}

        className="w-full border rounded-xl px-4 py-3 outline-none focus:ring-2 focus:ring-blue-500"

      />

    </div>
  );
};

export default InputField;