import express from "express";
import jwt from "jsonwebtoken";
import User from "../models/User.js";       // add .js extension in ESM
import auth from "../middleware/auth.js";  // add .js extension in ESM

const router = express.Router();

// ==========================
// Signup Route
// ==========================
router.post("/signup", async (req, res) => {
  try {
    const { email, password, phone, name } = req.body;

    // Check if user already exists
    let user = await User.findOne({ email });
    if (user) {
      return res.status(400).json({ message: "User already exists" });
    }

    // Create new user
    user = new User({
      email,
      password,
      phone,
      name,
    });

    await user.save();

    // Create JWT token
    const token = jwt.sign({ userId: user._id }, process.env.JWT_SECRET, {
      expiresIn: "7d",
    });

    res.status(201).json({
      message: "User created successfully",
      token,
      user: {
        id: user._id,
        email: user.email,
        name: user.name,
        phone: user.phone,
      },
    });
  } catch (error) {
    console.error("Signup Error:", error);
    res.status(500).json({ message: "Server error" });
  }
});

// ==========================
// Signin Route
// ==========================
router.post("/signin", async (req, res) => {
  try {
    const { email, password } = req.body;

    // Check if user exists
    const user = await User.findOne({ email });
    if (!user) {
      return res.status(400).json({ message: "Invalid credentials" });
    }

    // Validate password using model method
    const isMatch = await user.comparePassword(password);
    if (!isMatch) {
      return res.status(400).json({ message: "Invalid credentials" });
    }

    // Update user activity
    user.lastActive = new Date();
    user.isOnline = true;
    await user.save();

    // Create JWT token
    const token = jwt.sign({ userId: user._id }, process.env.JWT_SECRET, {
      expiresIn: "7d",
    });

    res.json({
      message: "Sign in successful",
      token,
      user: {
        id: user._id,
        email: user.email,
        name: user.name,
        phone: user.phone,
        isAdmin: user.email === '123@gmail.com'
      },
    });
  } catch (error) {
    console.error("Signin Error:", error);
    res.status(500).json({ message: "Server error" });
  }
});

// ==========================
// Get Current User (Protected)
// ==========================
router.get("/me", auth, async (req, res) => {
  try {
    const user = await User.findById(req.user.userId).select("-password");
    res.json(user);
  } catch (error) {
    console.error("Get User Error:", error);
    res.status(500).json({ message: "Server error" });
  }
});

// ==========================
// Get All Users (Admin only)
// ==========================
router.get("/users", auth, async (req, res) => {
  try {
    const users = await User.find().select("-password").sort({ createdAt: -1 });
    res.json(users);
  } catch (error) {
    console.error("Get Users Error:", error);
    res.status(500).json({ message: "Server error" });
  }
});

// ==========================
// Delete User (Admin only)
// ==========================
router.delete("/users/:userId", auth, async (req, res) => {
  try {
    const { userId } = req.params;
    const deletedUser = await User.findByIdAndDelete(userId);
    
    if (!deletedUser) {
      return res.status(404).json({ message: "User not found" });
    }

    res.json({ message: "User deleted successfully" });
  } catch (error) {
    console.error("Delete User Error:", error);
    res.status(500).json({ message: "Server error" });
  }
});

// ==========================
// Create User (Admin only)
// ==========================
router.post("/create-user", auth, async (req, res) => {
  try {
    const { email, password, phone, name } = req.body;

    // Check if user already exists
    let user = await User.findOne({ email });
    if (user) {
      return res.status(400).json({ message: "User already exists" });
    }

    // Create new user
    user = new User({
      email,
      password,
      phone,
      name,
    });

    await user.save();

    res.status(201).json({
      message: "User created successfully",
      user: {
        id: user._id,
        email: user.email,
        name: user.name,
        phone: user.phone,
      },
    });
  } catch (error) {
    console.error("Create User Error:", error);
    res.status(500).json({ message: "Server error" });
  }
});

// ==========================
// Update User Activity
// ==========================
router.patch("/activity", auth, async (req, res) => {
  try {
    const user = await User.findById(req.user.userId);
    if (!user) {
      return res.status(404).json({ message: "User not found" });
    }

    user.lastActive = new Date();
    user.isOnline = true;
    await user.save();

    res.json({ message: "Activity updated" });
  } catch (error) {
    console.error("Update Activity Error:", error);
    res.status(500).json({ message: "Server error" });
  }
});

// ==========================
// Sign Out (Set Offline)
// ==========================
router.post("/signout", auth, async (req, res) => {
  try {
    const user = await User.findById(req.user.userId);
    if (user) {
      user.isOnline = false;
      await user.save();
    }

    res.json({ message: "Signed out successfully" });
  } catch (error) {
    console.error("Sign Out Error:", error);
    res.status(500).json({ message: "Server error" });
  }
});

export default router;
